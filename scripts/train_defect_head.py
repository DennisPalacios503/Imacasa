"""Entrena la etapa 2 con defectos SINTÉTICOS sobre hojas localizadas por la etapa 1.

Declaración obligatoria: entrenado con defectos sintéticos; demuestra el mecanismo, no mide desempeño sobre
defectos reales de IMACASA. Las piezas "limpias" NO están confirmadas como OK (pueden tener manchas reales).
Cualquier métrica es "sobre defectos sintéticos" y la elección del umbral usa las fotos de validación.

Uso: python -m scripts.train_defect_head --photos CARPETA --val-ids DSC00437,... --output runs/defectos_v1
"""
import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from app import localization
from app.defect_head import DefectHead
from app.vision import VisionEngine, window_boxes
from scripts.synthetic_defects import KINDS, add_defects, window_labels

ROOT = Path(__file__).resolve().parent.parent


LONG_SIDE = 1600  # escala de las fotos de referencia y de la auditoría (1600x1200)


def load_photo(path, long_side=LONG_SIDE):
    image = ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    scale = long_side / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    return image


def image_key(path):
    stem = Path(path).stem
    m = re.search(r'DSC\d+', stem) or re.search(r'PC08_\d+', stem)
    return m.group(0) if m else stem


def auroc(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if not len(pos) or not len(neg):
        return None
    ranks = scores.argsort().argsort() + 1.0
    return float((ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def piece_scores(head, items):
    return [head.piece_score(head.window_probabilities(e)) for e in items]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--photos', type=Path, required=True)
    ap.add_argument('--val-ids', default='')
    ap.add_argument('--variants', type=int, default=6)
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--top-k', type=int, default=3)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-photos', type=int, default=0)
    a = ap.parse_args()
    if a.output.exists():
        raise SystemExit('Usar una carpeta de salida nueva: no se sobrescribe nada.')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device('cuda' if a.device == 'auto' and torch.cuda.is_available() else ('cpu' if a.device == 'auto' else a.device))
    engine = VisionEngine(str(ROOT / 'models/modelo_v2.pt'))
    val_ids = {v.strip() for v in a.val_ids.split(',') if v.strip()}
    files = sorted(p for p in a.photos.rglob('*') if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
    data, skipped, started = [], [], time.time()
    for path in files:
        key = image_key(path)
        try:
            localized, _ = localization.locate_blade_learned(load_photo(path))
        except localization.CaptureRejected:
            skipped.append(key)
            continue
        rgb = np.asarray(localized.convert('RGB'))
        mask = np.asarray(localized.getchannel('A')) > 127
        boxes = window_boxes(mask)
        rng = np.random.default_rng(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))
        clean, _, _, _ = engine.encode(localized)
        entry = {'id': key, 'clean': clean.cpu(), 'variants': []}
        for _ in range(a.variants):
            image, defect, listed = add_defects(rgb, mask, rng)
            if not listed:
                continue
            variant = Image.fromarray(image).convert('RGBA')
            variant.putalpha(localized.getchannel('A'))
            embeddings, _, _, _ = engine.encode(variant)
            entry['variants'].append((embeddings.cpu(), window_labels(boxes, defect), listed))
        data.append(entry)
        print(f'{key}: {len(boxes)} ventanas, {len(entry["variants"])} variantes ({time.time() - started:.0f} s)', flush=True)
        if a.max_photos and len(data) >= a.max_photos:
            break
    train = [d for d in data if d['id'] not in val_ids]
    val = [d for d in data if d['id'] in val_ids]
    if len(train) < 3:
        raise SystemExit(f'Hay {len(train)} fotos de entrenamiento: se necesitan al menos 3.')
    xs, ys = [], []
    for d in train:
        xs.append(d['clean'])
        ys.append(torch.zeros(len(d['clean'])))
        for emb, lab, _ in d['variants']:
            lab = torch.tensor(lab)
            keep = lab >= 0
            xs.append(emb[keep])
            ys.append(lab[keep].float())
    x, y = torch.cat(xs).to(device), torch.cat(ys).to(device)
    mean, std = x.mean(0), x.std(0).clamp_min(1e-4)
    z = (x - mean) / std
    weight = torch.zeros(1536, device=device, requires_grad=True)
    bias = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.Adam([weight, bias], lr=1e-2, weight_decay=1e-3)
    pos_weight = (y == 0).sum() / (y == 1).sum().clamp_min(1)
    for epoch in range(a.epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z @ weight + bias, y, pos_weight=pos_weight)
        loss.backward()
        opt.step()
        if (epoch + 1) % 100 == 0:
            print(f'epoch {epoch + 1} loss {loss.item():.4f}', flush=True)
    config = {'input_dim': 1536, 'top_k': a.top_k, 'piece_threshold': 0.5, 'kinds': list(KINDS)}
    head = DefectHead(weight.detach(), bias.detach(), mean, std, config)
    metrics = {'alcance': 'SOBRE DEFECTOS SINTÉTICOS de fotos de la misma sesión; no mide defectos reales ni generalización'}
    if val:
        wp, wl, clean_scores, defect_scores = [], [], [], []
        for d in val:
            clean_scores.append(head.piece_score(head.window_probabilities(d['clean'].to(device))))
            for emb, lab, _ in d['variants']:
                p = head.window_probabilities(emb.to(device)).cpu().numpy()
                defect_scores.append(head.piece_score(torch.tensor(p)))
                for pi, li in zip(p, lab):
                    if li >= 0:
                        wp.append(pi)
                        wl.append(li)
        cands = sorted(set(clean_scores + defect_scores))
        best = max(((np.mean([s <= t for s in clean_scores]) + np.mean([s > t for s in defect_scores])) / 2, t) for t in cands)
        config['piece_threshold'] = float(best[1])
        metrics.update(ventanas_auroc_val=auroc(wp, wl), pieza_balanced_accuracy_val=float(best[0]),
                       piezas_limpias_val=len(clean_scores), piezas_con_defecto_sintetico_val=len(defect_scores),
                       umbral_elegido_en_validacion=float(best[1]),
                       nota='El umbral se eligió con las mismas fotos de validación: cifra optimista.')
    else:
        metrics['nota'] = 'Sin fotos de validación: umbral 0.5 sin comprobar.'
    head.config = config
    a.output.mkdir(parents=True)
    out = a.output / 'clasificador_defectos.pt'
    torch.save({'state_dict': {'weight': weight.detach().cpu(), 'bias': bias.detach().cpu(), 'mean': mean.cpu(), 'std': std.cpu()},
                'config': config}, out)
    manifest = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'sha256': hashlib.sha256(out.read_bytes()).hexdigest(),
                'config': config, 'train_images': [d['id'] for d in train], 'val_images': [d['id'] for d in val],
                'fotos_sin_hoja_aceptada': skipped, 'variantes_por_foto': a.variants, 'epochs': a.epochs, 'metricas': metrics,
                'torch': torch.__version__, 'device': str(device),
                'scope': 'Entrenado con defectos sintéticos; demuestra el mecanismo, no mide desempeño sobre defectos reales de IMACASA. '
                         'Las piezas limpias no están confirmadas como OK. Las clases sintéticas son ilustrativas del equipo.'}
    (a.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(metrics, ensure_ascii=False, indent=1))
    print('Guardado en', a.output)


if __name__ == '__main__':
    main()
