"""Localización geométrica en fondo controlado, no reconocimiento semántico.

No recibe nombres, IDs ni polígonos de dataset. La máscara se calcula de los
píxeles recibidos. Un objeto ajeno de forma similar puede superar estas reglas.
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.vision import prepare_region, window_boxes

PROFILE_PATH = Path(__file__).with_name('capture_profile.json')
PROFILE = json.loads(PROFILE_PATH.read_text(encoding='utf8'))
PROFILE_SHA256 = hashlib.sha256(PROFILE_PATH.read_bytes()).hexdigest()


LOCALIZER_PATH = Path(os.getenv('LOCALIZER_PATH', str(Path(__file__).resolve().parent.parent / 'models/localizador_hoja.pt')))
# Criterios del localizador entrenado. Son operativos y provisionales, no calibrados con datos de planta.
LEARNED_POLICY = {'method': 'learned-segmenter-v1', 'min_confidence': 0.70, 'min_area_fraction': 0.01,
                  'max_area_fraction': 0.60, 'secondary_object_ratio': 0.25, 'minimum_aspect_ratio': 2.0,
                  'minimum_solidity': 0.50}
LEARNED_POLICY_SHA256 = hashlib.sha256(json.dumps(LEARNED_POLICY, sort_keys=True).encode()).hexdigest()


class CaptureRejected(ValueError):
    pass


@lru_cache(maxsize=1)
def load_localizer():
    """Carga el segmentador entrenado (solo tensores, weights_only). None si el archivo no existe."""
    if not LOCALIZER_PATH.exists():
        return None
    import torch

    from app.localizer_net import Localizer
    raw = LOCALIZER_PATH.read_bytes()
    checkpoint = torch.load(LOCALIZER_PATH, map_location='cpu', weights_only=True)
    model = Localizer()
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint['config'], hashlib.sha256(raw).hexdigest()


def locate_blade_learned(image):
    """Segmenta la hoja con el modelo entrenado. Rechaza: sin hoja, varias hojas, baja confianza, forma o tamaño dudosos."""
    from app.localizer_net import predict_probability
    model, config, sha = load_localizer()
    rgb, _ = prepare_region(image.convert('RGB'))
    pixels = np.asarray(rgb)
    height, width = pixels.shape[:2]
    probability = predict_probability(model, pixels, long_side=config['input_long_side'])
    binary = (probability > config['threshold']).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = [(int(stats[i, cv2.CC_STAT_AREA]), i) for i in range(1, count)]
    areas = [a for a in areas if a[0] >= height * width * 0.002]
    if not areas:
        raise CaptureRejected('No se reconoció una hoja de machete en la imagen. Verificá que la hoja esté completa y visible.')
    areas.sort(reverse=True)
    if len(areas) > 1 and areas[1][0] >= areas[0][0] * LEARNED_POLICY['secondary_object_ratio']:
        raise CaptureRejected('Se reconocieron varias hojas u objetos parecidos. Dejá una sola hoja en el encuadre.')
    mask = (labels == areas[0][1]).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    mask[:] = 0
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    region = mask > 0
    confidence = float(probability[region].mean())
    if confidence < LEARNED_POLICY['min_confidence']:
        raise CaptureRejected('El localizador no está seguro de que sea una hoja de machete. Mejorá el encuadre y la iluminación.')
    area_fraction = float(region.mean())
    if not LEARNED_POLICY['min_area_fraction'] <= area_fraction <= LEARNED_POLICY['max_area_fraction']:
        raise CaptureRejected('La hoja ocupa un área incompatible. Revisá la distancia de la cámara y el encuadre.')
    x, y, w, h = cv2.boundingRect(contour)
    sides = sorted(cv2.minAreaRect(contour)[1])
    aspect = sides[1] / max(sides[0], 1.)
    solidity = cv2.contourArea(contour) / max(cv2.contourArea(cv2.convexHull(contour)), 1.)
    if aspect < LEARNED_POLICY['minimum_aspect_ratio'] or solidity < LEARNED_POLICY['minimum_solidity']:
        raise CaptureRejected('La forma reconocida no corresponde a una hoja alargada. Revisá perspectiva y oclusiones.')
    if sides[0] < PROFILE['minimum_short_side_pixels']:
        raise CaptureRejected('La hoja tiene muy pocos píxeles de ancho para inspeccionarla. Acercá la cámara.')
    clipped = float(np.mean(np.all(pixels[region] >= 250, axis=1) | np.all(pixels[region] <= 5, axis=1)))
    if clipped > PROFILE['maximum_clipped_fraction']:
        raise CaptureRejected('Demasiada superficie está saturada o negra. Ajustá exposición e iluminación.')
    try:
        boxes = window_boxes(region)
    except ValueError as exc:
        raise CaptureRejected(str(exc)) from exc
    covered = np.zeros(region.shape, bool)
    for bx, by in boxes:
        covered[by:by + 48, bx:bx + 48] = True
    coverage = float((covered & region).sum() / region.sum())
    if len(boxes) < PROFILE['minimum_windows'] or coverage < PROFILE['minimum_coverage']:
        raise CaptureRejected('No hay suficiente superficie útil para las ventanas del modelo. Revisá escala y encuadre.')
    polygon = cv2.approxPolyDP(contour, .002 * cv2.arcLength(contour, True), True).reshape(-1, 2).tolist()
    localized = rgb.convert('RGBA')
    localized.putalpha(Image.fromarray(mask))
    metadata = {'method': LEARNED_POLICY['method'], 'localizer_sha256': sha, 'policy_sha256': LEARNED_POLICY_SHA256,
                'bbox': [x, y, w, h], 'polygon': polygon, 'area_fraction': area_fraction, 'confidence': confidence,
                'aspect_ratio': float(aspect), 'solidity': float(solidity), 'clipped_fraction': clipped,
                'touches_frame_edge': bool(x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1),
                'windows': len(boxes), 'coverage': coverage, 'semantic_identity_verified': False,
                'threshold_recalibrated_for_auto': False,
                'meaning': 'Superficie candidata de pieza segmentada por un modelo ajustado a fotos de una sola sesión; '
                           'no es localización de defectos ni mide generalización.'}
    return localized, metadata


def locate_surface(image):
    """Localizador entrenado si el checkpoint existe; si no, el geométrico de fondo controlado."""
    if load_localizer() is not None:
        localized, metadata = locate_blade_learned(image)
        return localized, metadata, 'automatic_learned'
    localized, metadata = locate_blade(image)
    return localized, metadata, 'automatic_controlled'


def locate_blade(image):
    """Devuelve una máscara de superficie a resolución original y sus evidencias."""
    rgb, _ = prepare_region(image.convert('RGB'))  # valida dimensiones antes de OpenCV
    pixels = np.asarray(rgb)
    height, width = pixels.shape[:2]
    band = max(3, round(min(height, width) * PROFILE['border_fraction']))
    border = np.zeros((height, width), bool)
    border[:band] = True
    border[-band:] = True
    border[:, :band] = True
    border[:, -band:] = True
    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB).astype(np.float32)
    background = np.median(lab[border], axis=0)
    distance = np.linalg.norm(lab - background, axis=2)
    uniformity = float(np.mean(distance[border] <= PROFILE['background_tolerance_lab']))
    if uniformity < PROFILE['minimum_uniform_border_fraction']:
        raise CaptureRejected('Fondo no uniforme o pieza demasiado cerca del borde. Usá una superficie mate contrastante y dejá margen alrededor de la hoja.')
    foreground = (distance > PROFILE['foreground_distance_lab']).astype(np.uint8) * 255
    # Cerrar huecos pequeños del contorno; llenar el interior conserva manchas/reflejos
    # en el RGB. Nunca se elimina una posible anomalía del interior de la hoja.
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    objects = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= height * width * PROFILE['secondary_object_fraction']]
    if not objects:
        raise CaptureRejected('No se encontró una pieza con contraste suficiente. Revisá el fondo, la iluminación y la posición.')
    if len(objects) != 1:
        raise CaptureRejected('Se encontraron varios objetos. Retirá manos, otras piezas y elementos del área de captura.')
    mask = (labels == objects[0]).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea)
    mask[:] = 0
    cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
    x, y, w, h = cv2.boundingRect(contour)
    if x <= band or y <= band or x + w >= width - band or y + h >= height - band:
        raise CaptureRejected('La pieza está cortada o demasiado cerca del encuadre. Recolocala y capturá la hoja completa.')
    area_fraction = float(np.mean(mask > 0))
    if not PROFILE['minimum_area_fraction'] <= area_fraction <= PROFILE['maximum_area_fraction']:
        raise CaptureRejected('La pieza ocupa un área incompatible con el perfil. Revisá distancia de cámara y encuadre.')
    sides = sorted(cv2.minAreaRect(contour)[1])
    aspect = sides[1] / max(sides[0], 1.)
    solidity = cv2.contourArea(contour) / max(cv2.contourArea(cv2.convexHull(contour)), 1.)
    if not PROFILE['minimum_aspect_ratio'] <= aspect <= PROFILE['maximum_aspect_ratio'] or solidity < PROFILE['minimum_solidity']:
        raise CaptureRejected('La forma no corresponde a una hoja alargada bajo este perfil. Revisá perspectiva, oclusiones y orientación de captura.')
    if sides[0] < PROFILE['minimum_short_side_pixels']:
        raise CaptureRejected('La hoja tiene muy pocos píxeles de ancho para inspeccionarla. Acercá la cámara manteniendo toda la pieza visible.')
    region = mask > 0
    clipped = float(np.mean(np.all(pixels[region] >= 250, axis=1) | np.all(pixels[region] <= 5, axis=1)))
    if clipped > PROFILE['maximum_clipped_fraction']:
        raise CaptureRejected('Demasiada superficie está saturada o negra. Ajustá exposición e iluminación antes de inspeccionar.')
    try:
        boxes = window_boxes(region)
    except ValueError as exc:
        raise CaptureRejected(str(exc)) from exc
    covered = np.zeros(region.shape, bool)
    for bx, by in boxes:
        covered[by:by + 48, bx:bx + 48] = True
    coverage = float((covered & region).sum() / region.sum())
    if len(boxes) < PROFILE['minimum_windows'] or coverage < PROFILE['minimum_coverage']:
        raise CaptureRejected('No hay suficiente superficie útil para las ventanas del modelo. Revisá escala y encuadre.')
    polygon = cv2.approxPolyDP(contour, .002 * cv2.arcLength(contour, True), True).reshape(-1, 2).tolist()
    localized = rgb.convert('RGBA')
    localized.putalpha(Image.fromarray(mask))
    metadata = {'method': PROFILE['version'], 'profile_sha256': PROFILE_SHA256,
                'bbox': [x, y, w, h], 'polygon': polygon, 'area_fraction': area_fraction,
                'aspect_ratio': float(aspect), 'solidity': float(solidity),
                'border_uniformity': uniformity, 'clipped_fraction': clipped,
                'windows': len(boxes), 'coverage': coverage, 'semantic_identity_verified': False,
                'threshold_recalibrated_for_auto': False,
                'meaning': 'Superficie candidata de pieza; no localización de defectos.'}
    return localized, metadata


def resolve_region(image, polygon=None, region_mode='auto'):
    if region_mode not in {'auto', 'manual', 'full_frame'}:
        raise ValueError('region_mode debe ser auto, manual o full_frame.')
    if polygon is not None:
        prepare_region(image, polygon)
        return image, polygon, 'manual', None
    if image.mode == 'RGBA' and image.getextrema()[-1][0] < 255:
        prepare_region(image)
        return image, None, 'alpha', None
    if region_mode == 'manual':
        raise CaptureRejected('Seleccioná la superficie con al menos tres puntos o utilizá localización automática en fondo controlado.')
    if region_mode == 'full_frame':
        return image, None, 'full_frame', None
    localized, metadata, source = locate_surface(image)
    return localized, None, source, metadata
