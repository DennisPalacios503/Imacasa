"""Motor de ventanas v2. No aprende etiquetas industriales."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

THRESHOLD = 1.2827057838439941
TILE = 48
STRIDE = 24
MAX_WINDOWS = 2500


def select_device(requested, cuda_available):
    if requested not in {'auto', 'cpu', 'cuda'}:
        raise ValueError('DEVICE debe ser auto, cpu o cuda.')
    if requested == 'cuda' and not cuda_available:
        raise RuntimeError('Se solicitó GPU pero CUDA no está disponible. Revisar instalación/controlador o usar DEVICE=cpu.')
    return 'cuda' if requested == 'cuda' or (requested == 'auto' and cuda_available) else 'cpu'


def verdict(score, threshold=THRESHOLD):
    if not math.isfinite(score) or score < 0:
        raise ValueError('Puntuación inválida')
    return 'DEFECTO' if score > threshold else 'OK'


def confidence_index(score, threshold=THRESHOLD):
    """Índice de separación del umbral. NO probabilidad calibrada."""
    return 0.5 + 0.5 * (1 - math.exp(-abs(score - threshold) / threshold))


def prepare_region(image, polygon=None):
    if min(image.size) < TILE or max(image.size) > 4096:
        raise ValueError('Usá una imagen de al menos 48×48 y máximo 4096 píxeles por lado.')
    rgb = image.convert('RGB')
    mask = np.asarray(image.getchannel('A')) > 127 if image.mode == 'RGBA' else np.ones((image.height, image.width), bool)
    if polygon is not None:
        if not isinstance(polygon, list) or not 3 <= len(polygon) <= 100:
            raise ValueError('La región necesita entre 3 y 100 puntos.')
        points = []
        for point in polygon:
            if not isinstance(point, list) or len(point) != 2:
                raise ValueError('Cada punto debe tener dos coordenadas.')
            x, y = point
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (x, y)):
                raise ValueError('Coordenadas inválidas.')
            if not (0 <= x < image.width and 0 <= y < image.height):
                raise ValueError('La región sale de la imagen.')
            points.append((x, y))
        selected = Image.new('L', image.size, 0)
        ImageDraw.Draw(selected).polygon(points, fill=255)
        mask &= np.asarray(selected) > 0
    if not mask.any():
        raise ValueError('La región está vacía.')
    return rgb, mask


def window_boxes(mask):
    yy, xx = np.where(mask)
    height, width = mask.shape
    boxes = []
    for y in range(int(yy.min()), min(int(yy.max()) + 1, height - TILE + 1), STRIDE):
        for x in range(int(xx.min()), min(int(xx.max()) + 1, width - TILE + 1), STRIDE):
            m = mask[y:y + TILE, x:x + TILE]
            if m.shape == (TILE, TILE) and m.mean() >= .90:
                boxes.append((x, y))
                if len(boxes) > MAX_WINDOWS:
                    raise ValueError('Región demasiado extensa: recortá la superficie de interés.')
    if not boxes:
        raise ValueError('No hay superficie suficiente para ventanas de 48×48. Ampliá la región.')
    return boxes


class VisionEngine:
    def __init__(self, model_path):
        import torch
        from torchvision.models import wide_resnet50_2
        from torchvision.models.feature_extraction import create_feature_extractor

        self.torch = torch
        self.device = torch.device(select_device(os.getenv('DEVICE', 'auto').lower(), torch.cuda.is_available()))
        torch.set_num_threads(max(1, int(os.getenv('TORCH_THREADS', '4'))))
        path = Path(model_path)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = json.loads(path.with_name('manifest.json').read_text(encoding='utf8'))
        if self.sha256 != manifest['model_sha256']:
            raise ValueError('El hash del modelo no coincide con su manifiesto.')
        policy_path = path.with_name('politica_demo.json')
        self.policy_sha256 = hashlib.sha256(policy_path.read_bytes()).hexdigest()
        if self.policy_sha256 != manifest.get('policy_sha256'):
            raise ValueError('La política no coincide con su manifiesto.')
        self.policy = json.loads(policy_path.read_text(encoding='utf8'))
        self.threshold = float(self.policy['threshold'])
        if not math.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError('Umbral inválido.')
        self.model_version = manifest.get('model_version', 'local-window-v0.2')
        self.data_version = manifest.get('data_version', 'pc08-provisional-2ref-v1')
        # El checkpoint propio contiene TorchVersion como metadato en torch 2.11.
        # Se permite solo ese tipo, manteniendo weights_only=True.
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        cfg = checkpoint['config']
        if (cfg['tile'], cfg['stride'], cfg['input'], cfg['min_coverage']) != (48, 24, 224, .9):
            raise ValueError('Checkpoint incompatible con el preprocesamiento.')
        self.net = create_feature_extractor(wide_resnet50_2(weights=None),
                                           return_nodes={'layer2': 'l2', 'layer3': 'l3'})
        self.net.load_state_dict(checkpoint['extractor_state_dict'], strict=True)
        self.net.eval().to(self.device)
        self.net.requires_grad_(False)
        self.memory_format = torch.channels_last if os.getenv('CHANNELS_LAST', '1') == '1' else torch.contiguous_format
        self.net.to(memory_format=self.memory_format)
        self.banks = {k: v.to(self.device) for k, v in checkpoint['banks'].items()}
        self.bank = torch.cat(list(self.banks.values()))
        self.bank_reference_ids = [k for k, v in self.banks.items() for _ in range(len(v))]
        if self.bank.ndim != 2 or not len(self.bank) or self.bank.shape[1] != 1536 or not torch.isfinite(self.bank).all():
            raise ValueError('Banco de referencia inválido.')
        self.mean = torch.tensor([.485, .456, .406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=self.device)[None, :, None, None]
        self.runtime = {'device': str(self.device), 'torch': torch.__version__,
                        'gpu': torch.cuda.get_device_name(0) if self.device.type == 'cuda' else None,
                        'threads': torch.get_num_threads(), 'reference_images': len(self.banks),
                        'reference_windows': len(self.bank), 'feature_dimensions': 1536}
        self.head, self.verdict_source = None, 'anomaly-detector'
        head_path = Path(os.getenv('DEFECT_HEAD_PATH', str(path.with_name('clasificador_defectos.pt'))))
        if head_path.exists() and os.getenv('VERDICT_SOURCE', 'classifier') == 'classifier':
            from app.defect_head import DefectHead
            head_manifest = json.loads(head_path.with_name('clasificador_defectos_manifest.json').read_text(encoding='utf8'))
            self.head = DefectHead.load(head_path, self.device)
            if self.head.sha256 != head_manifest['sha256']:
                raise ValueError('El hash del clasificador no coincide con su manifiesto.')
            self.verdict_source = 'synthetic-classifier'
            self.head_scope = head_manifest['scope']
        self.runtime['defect_classifier'] = self.head.sha256 if self.head else None
        self.runtime['memory_format'] = 'channels_last' if self.memory_format == torch.channels_last else 'contiguous'

    def encode(self, image, polygon=None):
        """El mismo preproceso y extractor para ajuste, evaluación e inferencia."""
        torch = self.torch
        rgb, mask = prepare_region(image, polygon)
        boxes = window_boxes(mask)
        output = []
        covered = np.zeros(mask.shape, bool)
        with torch.inference_mode():
            for start in range(0, len(boxes), 32):
                patches = []
                for x, y in boxes[start:start + 32]:
                    a = np.asarray(rgb.crop((x, y, x + TILE, y + TILE))).copy()
                    a[~mask[y:y + TILE, x:x + TILE]] = [124, 116, 104]
                    patches.append(np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BILINEAR)).copy())
                    covered[y:y + TILE, x:x + TILE] = True
                x = torch.from_numpy(np.stack(patches)).to(device=self.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255
                if self.memory_format == torch.channels_last:
                    x = x.contiguous(memory_format=self.memory_format)
                features = self.net((x - self.mean) / self.std)
                embeddings = torch.cat([torch.nn.functional.adaptive_avg_pool2d(features[k], 1).flatten(1)
                                        for k in ['l2', 'l3']], dim=1)
                output.append(embeddings)
        return torch.cat(output), boxes, mask, covered

    def distances(self, embeddings, bank=None):
        torch = self.torch
        active = self.bank if bank is None else bank
        values, indices = [], []
        with torch.inference_mode():
            for batch in embeddings.split(128):
                nearest = torch.cdist(batch[None], active[None]).squeeze(0).min(dim=1)
                values.extend(nearest.values.cpu().tolist())
                indices.extend(nearest.indices.cpu().tolist())
        return values, indices

    def predict(self, image, polygon=None, include_evidence=False):
        embeddings, boxes, mask, covered = self.encode(image, polygon)
        distances, indices = self.distances(embeddings)
        score = float(np.quantile(distances, .95))
        result = {'verdict': verdict(score, self.threshold), 'confidence': confidence_index(score, self.threshold),
                'anomaly_score': score, 'threshold': self.threshold, 'windows': len(boxes),
                'region_coverage': float((covered & mask).sum() / mask.sum())}
        result['verdict_source'] = self.verdict_source
        probabilities = None
        if self.head is not None:
            probabilities = self.head.window_probabilities(embeddings)
            piece = self.head.piece_score(probabilities)
            threshold = self.head.threshold
            result['anomaly_verdict'] = result['verdict']
            result['verdict'] = 'DEFECTO' if piece > threshold else 'OK'
            result['confidence'] = confidence_index(piece, threshold)
            result['classifier'] = {'score': piece, 'threshold': threshold, 'top_k': self.head.config['top_k'],
                                    'sha256': self.head.sha256, 'scope': self.head_scope}
        if include_evidence:
            result['window_evidence'] = [
                {'x': x, 'y': y, 'size': TILE, 'distance': d,
                 'nearest_reference': self.bank_reference_ids[i],
                 **({'defect_probability': float(probabilities[n])} if probabilities is not None else {})}
                for n, ((x, y), d, i) in enumerate(zip(boxes, distances, indices))]
        return result
