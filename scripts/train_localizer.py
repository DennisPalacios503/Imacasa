"""Entrena el localizador de la hoja (etapa 1). Segmentación binaria 'hoja'; NO usa etiquetas de defecto.

Entradas admitidas (se pueden mezclar):
  --labelme CARPETA   imágenes + JSON de labelme (polígonos con etiqueta 'hoja')
  --coco CARPETA      carpeta con _annotations.coco.json (Roboflow/CVAT, polígonos)
  --coco-categories filtra clases
Ejemplo (Kaggle T4):
  python -m scripts.train_localizer --labelme /kaggle/input/etiquetas --val-ids 140,157,160,166 --output runs/localizador_v1
Guarda localizador_hoja.pt (solo tensores y datos simples), manifest.json y val_overlays.png en una carpeta NUEVA.
La métrica es IoU de máscaras de hoja en pocas imágenes de validación: no mide defectos ni generaliza por sí sola.
"""
import argparse
import hashlib
import json
import platform
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.localizer_net import Localizer, predict_probability

ROOT = Path(__file__).resolve().parents[1]
LABEL = 'hoja'


def image_id(path):
    m = re.search(r'PC08_(\d+)', Path(path).name)
    return m.group(1) if m else Path(path).stem


def read_labelme(folder):
    items = []
    for js in sorted(Path(folder).rglob('*.json')):
        d = json.loads(js.read_text(encoding='utf8'))
        if 'shapes' not in d:
            continue
        image = next((p for p in [js.with_name(Path(d['imagePath']).name), js.with_suffix('.jpg'), js.with_suffix('.png')]
                      if p.exists()), None)
        if image is None:
            raise FileNotFoundError(f'No se encontró la imagen de {js.name}')
        mask = np.zeros((d['imageHeight'], d['imageWidth']), np.uint8)
        for s in d['shapes']:
            if s['label'] == LABEL and s.get('shape_type', 'polygon') == 'polygon' and len(s['points']) >= 3:
                cv2.fillPoly(mask, [np.round(np.array(s['points'])).astype(np.int32)], 1)
        items.append((image, mask))
    return items


def read_masks(folder):
    # carpeta con imagen.jpg|png e imagen_mask.png (0/255), como las deja el notebook de auto-etiquetado
    items = []
    for mp in sorted(Path(folder).rglob('*_mask.png')):
        stem = mp.name[:-len('_mask.png')]
        image = next((q for q in mp.parent.glob(stem + '.*') if q.suffix.lower() in ('.jpg', '.jpeg', '.png') and q != mp), None)
        if image is None:
            continue
        mask = (cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        items.append((image, mask))
    return items


def read_coco(folder, categories=None):
    items = []
    for js in sorted(Path(folder).rglob('*coco*.json')):
        d = json.loads(js.read_text(encoding='utf8'))
        names = {c['id']: c['name'] for c in d['categories']}
        by_image = {}
        for a in d['annotations']:
            if a.get('iscrowd') or not isinstance(a.get('segmentation'), list):
                continue
            if categories and names[a['category_id']] not in categories:
                continue
            by_image.setdefault(a['image_id'], []).append(a['segmentation'])
        for im in d['images']:
            path = js.parent / im['file_name']
            if not path.exists() or im['id'] not in by_image:
                continue
            mask = np.zeros((im['height'], im['width']), np.uint8)
            for polys in by_image[im['id']]:
                for poly in polys:
                    if len(poly) >= 6:
                        cv2.fillPoly(mask, [np.round(np.array(poly).reshape(-1, 2)).astype(np.int32)], 1)
            items.append((path, mask))
    return items


def load_rgb(path, long_side):
    bgr = cv2.imread(str(path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def augment(rgb, mask, crop, rng):
    h, w = mask.shape
    scale = rng.uniform(0.35, 0.9) * crop / min(h, w) * rng.uniform(1.0, 2.2)
    nh, nw = max(crop // 2, round(h * scale)), max(crop // 2, round(w * scale))
    rgb, mask = cv2.resize(rgb, (nw, nh)), cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
    ph, pw = max(0, crop - nh), max(0, crop - nw)
    rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)))
    mask = np.pad(mask, ((0, ph), (0, pw)))
    y, x = rng.randint(0, rgb.shape[0] - crop), rng.randint(0, rgb.shape[1] - crop)
    rgb, mask = rgb[y:y + crop, x:x + crop], mask[y:y + crop, x:x + crop]
    if rng.random() < .5:
        rgb, mask = rgb[:, ::-1], mask[:, ::-1]
    if rng.random() < .5:
        rgb, mask = rgb[::-1], mask[::-1]
    k = rng.randint(0, 3)
    rgb, mask = np.rot90(rgb, k), np.rot90(mask, k)
    f = rgb.astype(np.float32)
    f = (f - 128) * rng.uniform(.7, 1.3) + 128 + rng.uniform(-35, 35)
    f = 255 * np.clip(f / 255, 0, 1) ** rng.uniform(.7, 1.4)
    if rng.random() < .25:
        f = cv2.GaussianBlur(f, (0, 0), rng.uniform(.5, 2.5))
    return np.clip(f, 0, 255).astype(np.uint8), np.ascontiguousarray(mask)


def dice_bce(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter, total = (p * target).sum((1, 2, 3)), (p + target).sum((1, 2, 3))
    return bce + (1 - (2 * inter + 1) / (total + 1)).mean()


def iou(pred, truth):
    union = (pred | truth).sum()
    return float((pred & truth).sum() / union) if union else 1.0


def evaluate(model, rows, device, infer_size):
    model.eval()
    scores = []
    for path, mask in rows:
        p = predict_probability(model, load_rgb(path, infer_size), infer_size, device)
        scores.append({'id': image_id(path), 'iou': iou(p > .5, mask > 0)})
    return scores


def overlays(model, rows, device, infer_size, out):
    tiles = []
    for path, mask in rows[:8]:
        rgb = load_rgb(path, infer_size)
        p = predict_probability(model, rgb, infer_size, device) > .5
        ov = rgb.copy()
        ov[p] = (0.55 * ov[p] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
        cnt, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(ov, cnt, -1, (255, 0, 0), max(2, ov.shape[1] // 400))
        t = cv2.resize(ov, (400, round(400 * ov.shape[0] / ov.shape[1])))
        canvas = np.zeros((320, 400, 3), np.uint8)
        canvas[:min(320, t.shape[0])] = t[:320]
        tiles.append(canvas)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imwrite(str(out), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--labelme', action='append', default=[])
    ap.add_argument('--coco', action='append', default=[])
    ap.add_argument('--coco-categories', nargs='*')
    ap.add_argument('--masks', action='append', default=[], help='carpeta con imagen + imagen_mask.png (auto-etiquetado revisado)')
    ap.add_argument('--exclude', default='', help='ids PC08_NNN (o nombres) de máscaras rechazadas en la revisión visual, separados por coma')
    ap.add_argument('--val-ids', default='')
    ap.add_argument('--backbone', default=str(ROOT / 'models/modelo_v2.pt'), help='checkpoint existente o "imagenet" (descarga torchvision)')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--infer-size', type=int, default=1024)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--repeat', type=int, default=4)
    ap.add_argument('--device', default='auto')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    if a.output.exists():
        raise SystemExit('Usar una carpeta de salida nueva: no se sobrescribe nada.')
    excluded = {v.strip() for v in a.exclude.split(',') if v.strip()}
    auto = [r for f in a.masks for r in read_masks(f)]
    # la exclusión (revisión visual y fotos de examen) solo afecta a las máscaras automáticas
    auto = [r for r in auto if image_id(r[0]) not in excluded and Path(r[0]).stem not in excluded]
    rows = [r for f in a.labelme for r in read_labelme(f)] + [r for f in a.coco for r in read_coco(f, a.coco_categories)] + auto
    rows = [(p, m) for p, m in rows if m.any()]
    if len(rows) < 4:
        raise SystemExit(f'Hay {len(rows)} imágenes con máscara: se necesitan más.')
    val_ids = {v.strip() for v in a.val_ids.split(',') if v.strip()}
    val = [r for r in rows if image_id(r[0]) in val_ids]
    train = [r for r in rows if image_id(r[0]) not in val_ids]
    print(f'entrenamiento={len(train)} validación={len(val)}')
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = torch.device('cuda' if a.device == 'auto' and torch.cuda.is_available() else ('cpu' if a.device == 'auto' else a.device))
    state, source = None, 'imagenet-torchvision'
    if a.backbone != 'imagenet':
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            state = torch.load(a.backbone, map_location='cpu', weights_only=True)['extractor_state_dict']
        source = 'extractor de ' + Path(a.backbone).name
    if state is None:
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
        state = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).state_dict()
    model = Localizer(state).to(device)
    head = [p for n, p in model.named_parameters() if not n.startswith('body.')]
    opt = torch.optim.AdamW([{'params': model.body.parameters(), 'lr': 1e-4}, {'params': head, 'lr': 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    images = [(load_rgb(p, a.infer_size), m) for p, m in train]
    rng = random.Random(a.seed)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')
    best, history, started = -1, [], time.time()
    for epoch in range(a.epochs):
        model.train()
        order = list(range(len(images))) * a.repeat
        rng.shuffle(order)
        losses = []
        for i in range(0, len(order), a.batch):
            xs, ys = zip(*[augment(*images[j], a.crop, rng) for j in order[i:i + a.batch]])
            x = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float().div(255).to(device)
            y = torch.from_numpy(np.stack(ys)).float().unsqueeze(1).to(device)
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                loss = dice_bce(model(x).float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()
        record = {'epoch': epoch + 1, 'loss': float(np.mean(losses))}
        if val and ((epoch + 1) % 5 == 0 or epoch + 1 == a.epochs):
            record['val_iou_mean'] = float(np.mean([s['iou'] for s in evaluate(model, val, device, a.infer_size)]))
        history.append(record)
        score = record.get('val_iou_mean', -record['loss'])
        if 'val_iou_mean' in record or not val:
            if score > best:
                best, best_state = score, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % 5 == 0:
            print(record, f'{time.time() - started:.0f}s', flush=True)
    model.load_state_dict(best_state)
    final = evaluate(model, val, device, a.infer_size) if val else []
    a.output.mkdir(parents=True)
    config = {'input_long_side': a.infer_size, 'threshold': 0.5, 'backbone_source': source, 'label': LABEL}
    torch.save({'state_dict': best_state, 'config': config}, a.output / 'localizador_hoja.pt')
    if val:
        overlays(model, val, device, a.infer_size, a.output / 'val_overlays.png')
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'config': config,
                'sha256': hashlib.sha256((a.output / 'localizador_hoja.pt').read_bytes()).hexdigest(),
                'train_images': [image_id(p) for p, _ in train], 'val_images': [image_id(p) for p, _ in val],
                'val_iou': final, 'val_iou_mean': float(np.mean([s['iou'] for s in final])) if final else None,
                'epochs': a.epochs, 'history': history, 'torch': torch.__version__, 'python': platform.python_version(),
                'device': str(device), 'scope': 'IoU de máscaras de hoja en pocas imágenes de una sesión. No mide defectos, '
                                                 'no es una métrica industrial y no garantiza generalización a otras escenas.'}
    (a.output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    print('Guardado en', a.output, '| val IoU medio:', manifest['val_iou_mean'])


if __name__ == '__main__':
    main()
