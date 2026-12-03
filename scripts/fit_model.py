"""Reconstruye el modelo no paramétrico desde fotos; nunca sobrescribe el activo.

Uso: python -m scripts.fit_model --output runs/rebuild
No hay descenso de gradiente: el extractor ImageNet queda congelado. El banco se
vuelve a calcular y el umbral se deriva de controles cruzados, no de exploración.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from app.vision import VisionEngine

ROOT = Path(__file__).resolve().parents[1]


def read_selection(data):
    items = json.loads((data / 'seleccion.json').read_text(encoding='utf8'))
    if len({r['id'] for r in items}) != len(items):
        raise ValueError('IDs repetidos')
    for r in items:
        path = (data / r['file']).resolve()
        if not path.is_relative_to(data.resolve()):
            raise ValueError('Ruta fuera del dataset')
        if hashlib.sha256(path.read_bytes()).hexdigest() != r['sha256']:
            raise ValueError('Imagen modificada: ' + r['id'])
    return items


def fit(data, source, output):
    if output.resolve() == source.parent.resolve() or output.exists():
        raise ValueError('Usar una carpeta nueva; el modelo activo no se sobrescribe.')
    items = read_selection(data)
    refs = [r for r in items if r['role'] == 'referencia']
    if len(refs) < 2:
        raise ValueError('Se necesitan al menos dos referencias para controles cruzados.')
    output.mkdir(parents=True)
    model = VisionEngine(source)
    torch = model.torch
    torch.manual_seed(42)
    started = time.perf_counter()
    banks = {}
    for r in refs:
        with Image.open(data / r['file']) as im:
            banks[r['id']] = model.encode(im.convert('RGB'), r['polygon'])[0]
        print('Banco recalculado:', r['id'], tuple(banks[r['id']].shape), flush=True)
    controls = []
    for r in refs:
        other = torch.cat([v for k, v in banks.items() if k != r['id']])
        with Image.open(data / r['file']) as original:
            for brightness in [.8, 1., 1.2]:
                features = banks[r['id']] if brightness == 1. else model.encode(
                    ImageEnhance.Brightness(original.convert('RGB')).enhance(brightness), r['polygon'])[0]
                distances, _ = model.distances(features, other)
                controls.append({'id': r['id'], 'brightness': brightness,
                                 'score_p95': float(np.quantile(distances, .95)),
                                 'own_reference_excluded': True})
                print('Control:', controls[-1], flush=True)
    threshold = max(r['score_p95'] for r in controls)
    manifest = json.loads(source.with_name('manifest.json').read_text(encoding='utf8'))
    cfg = manifest['config'].copy()
    cfg.update(reference_ids=list(banks), threshold=threshold, selection=items,
               torch=str(torch.__version__), python=platform.python_version(),
               device=str(model.device), gpu=model.runtime['gpu'])
    model_file = output / 'modelo_v2.pt'
    torch.save({'banks': {k: v.cpu() for k, v in banks.items()},
                'extractor_state_dict': {k: v.cpu() for k, v in model.net.state_dict().items()},
                'config': cfg}, model_file)
    policy = model.policy.copy()
    policy.update(version='rebuild-demo-v0.2', threshold=threshold)
    policy_file = output / 'politica_demo.json'
    policy_file.write_text(json.dumps(policy, ensure_ascii=False, indent=2), encoding='utf8')
    manifest.update(model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
                    policy_sha256=hashlib.sha256(policy_file.read_bytes()).hexdigest(), config=cfg,
                    source='scripts.fit_model; banco reconstruido desde data/pc08',
                    model_version='local-window-v0.2-rebuild', parent_model_sha256=model.sha256)
    selection_sha = hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode('utf8')).hexdigest()
    manifest.update(data_version='pc08-selection-' + selection_sha[:12], selection_sha256=selection_sha,
                    model_version='local-window-v0.2-rebuild-' + manifest['model_sha256'][:12])
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    delta = {k: float((v.cpu() - model.banks[k].cpu()).abs().max()) for k, v in banks.items()
             if k in model.banks and v.shape == model.banks[k].shape}
    result = {'runtime': model.runtime, 'seconds': time.perf_counter() - started,
              'extractor_weight_updates': False, 'fit_kind': 'nonparametric_reference_memory',
              'reference_ids': list(banks), 'windows': sum(len(v) for v in banks.values()),
              'feature_dimensions': 1536, 'threshold': threshold, 'controls': controls,
              'bank_max_abs_difference_from_source': delta,
              'threshold_abs_difference_from_source': abs(threshold - model.threshold),
              'independent_test': False, 'industrial_validation': False,
              'exploration_images_used_for_fit': [], 'model_sha256': manifest['model_sha256']}
    (output / 'fit_results.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print('Ajuste terminado. Candidato guardado; NO promovido automáticamente.', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/pc08')
    parser.add_argument('--source', type=Path, default=ROOT / 'models/modelo_v2.pt')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/rebuild')
    args = parser.parse_args()
    fit(args.data, args.source, args.output)
