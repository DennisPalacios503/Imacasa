"""Defectos sintéticos para demostrar el mecanismo de la etapa 2.

NO son defectos reales de IMACASA ni su taxonomía: son clases ilustrativas del equipo (rayón, mancha, golpe,
picaduras) dibujadas sobre la hoja ya localizada. Todo lo que se entrene con ellos debe declararse como
"entrenado con defectos sintéticos; demuestra el mecanismo, no mide desempeño sobre defectos reales".
"""
import cv2
import numpy as np

KINDS = ('rayon', 'mancha', 'golpe', 'picaduras')
TILE = 48


def _point(mask, rng):
    ys, xs = np.nonzero(mask)
    i = int(rng.integers(len(ys)))
    return int(xs[i]), int(ys[i])


def _scratch(shape, unit, rng, cx, cy):
    alpha = np.zeros(shape, np.float32)
    length = unit * rng.uniform(4, 12)
    angle = rng.uniform(0, np.pi)
    pts, x, y = [(cx, cy)], float(cx), float(cy)
    for _ in range(3):
        angle += rng.normal(0, 0.25)
        x += np.cos(angle) * length / 3
        y += np.sin(angle) * length / 3
        pts.append((x, y))
    thickness = max(1, int(round(unit / 8 * rng.uniform(0.7, 1.6))))
    cv2.polylines(alpha, [np.round(np.array(pts)).astype(np.int32)], False, 1.0, thickness, cv2.LINE_AA)
    delta = np.full(shape + (3,), rng.choice([-55.0, 60.0]), np.float32)
    return alpha, delta, None


def _stain(shape, unit, rng, cx, cy):
    alpha = np.zeros(shape, np.float32)
    axes = (max(2, int(unit * rng.uniform(1.2, 3.5))), max(2, int(unit * rng.uniform(0.8, 2.5))))
    cv2.ellipse(alpha, (cx, cy), axes, rng.uniform(0, 180), 0, 360, 1.0, -1)
    noise = cv2.GaussianBlur(rng.random(shape).astype(np.float32), (0, 0), max(1.0, unit * 0.3))
    alpha *= np.clip(0.6 + noise * 0.8, 0, 1)
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(1.0, unit * 0.25)) * rng.uniform(0.45, 0.8)
    color = np.array([105, 68, 40], np.float32) + rng.normal(0, 8, 3)
    return alpha, color, 'blend'


def _dent(shape, unit, rng, cx, cy):
    radius = max(3.0, unit * rng.uniform(1.5, 3.5))
    h, w = shape
    y0, y1, x0, x1 = max(0, int(cy - radius)), min(h, int(cy + radius) + 1), max(0, int(cx - radius)), min(w, int(cx + radius) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = (xx - cx) / radius, (yy - cy) / radius
    falloff = np.clip(1 - (dx ** 2 + dy ** 2), 0, 1)
    theta = rng.uniform(0, 2 * np.pi)
    shade = (dx * np.cos(theta) + dy * np.sin(theta)) * falloff
    alpha = np.zeros(shape, np.float32)
    alpha[y0:y1, x0:x1] = falloff > 0.3
    delta = np.zeros(shape + (3,), np.float32)
    delta[y0:y1, x0:x1] = (shade * 70.0)[..., None]
    return alpha, delta, 'dent'


def _pits(shape, unit, rng, cx, cy):
    alpha = np.zeros(shape, np.float32)
    for _ in range(int(rng.integers(6, 22))):
        x, y = int(cx + rng.normal(0, unit * 1.5)), int(cy + rng.normal(0, unit * 1.5))
        cv2.circle(alpha, (x, y), max(1, int(unit / 10 * rng.uniform(0.8, 1.6))), 1.0, -1, cv2.LINE_AA)
    return alpha, np.full(shape + (3,), -75.0, np.float32), None


_MAKERS = {'rayon': _scratch, 'mancha': _stain, 'golpe': _dent, 'picaduras': _pits}


def add_defects(rgb, mask, rng, count=None, kinds=KINDS):
    """rgb uint8 HxWx3; mask bool HxW (hoja). Devuelve (imagen, máscara de defecto bool, lista de defectos)."""
    out = rgb.astype(np.float32).copy()
    shape = mask.shape
    unit = max(6, int(np.sqrt(mask.sum()) / 25))
    defect = np.zeros(shape, bool)
    listed = []
    total = int(count if count is not None else rng.integers(1, 4))
    order = [str(k) for k in rng.permutation(list(kinds))]
    for n in range(total):
        kind = order[n % len(order)]
        cx, cy = _point(mask, rng)
        alpha, delta, mode = _MAKERS[kind](shape, unit, rng, cx, cy)
        alpha = alpha * mask
        if mode == 'blend':
            weight = alpha[..., None]
            out = out * (1 - weight) + delta * weight
        elif mode == 'dent':
            out += delta * mask[..., None]
        else:
            out += delta * alpha[..., None]
        present = (alpha > 0.2) & mask
        if present.sum() >= 4:
            defect |= present
            listed.append({'tipo': kind, 'centro': [cx, cy], 'pixeles': int(present.sum())})
    return np.clip(out, 0, 255).astype(np.uint8), defect, listed


def window_labels(boxes, defect, min_fraction=0.02):
    """1 = ventana con defecto sintético; 0 = ventana sin ningún píxel de defecto; -1 = ambigua (se descarta)."""
    labels = []
    for x, y in boxes:
        window = defect[y:y + TILE, x:x + TILE]
        fraction = float(window.mean())
        labels.append(1 if fraction >= min_fraction else (0 if not window.any() else -1))
    return labels
