"""Estudio acotado: distancia euclídea frente a vectores normalizados L2.

Hipótesis: quitar magnitud del vector puede reducir cambios de iluminación, pero
también puede borrar señal útil. No promueve modelos ni usa etiquetas inventadas.
Se examina brillo en referencias y en el caso fallido conocido PC08_164;
no se presenta como comparación exhaustiva ni prueba independiente.
"""
import json
import time

import numpy as np
from PIL import Image, ImageEnhance

from app.main import ROOT
from app.vision import VisionEngine
from scripts.fit_model import read_selection


def main():
    model = VisionEngine(ROOT / 'models/modelo_v2.pt')
    torch = model.torch
    normalize = torch.nn.functional.normalize
    items = read_selection(ROOT / 'data/pc08')
    rows = []
    for r in items:
        control = r['role'] == 'referencia'
        bank = torch.cat([v for k, v in model.banks.items() if not control or k != r['id']])
        norm_bank = normalize(bank, dim=1)
        for brightness in ([.8, 1., 1.2] if control or r['id'] == 'PC08_164' else [1.]):
            start = time.perf_counter()
            if control and brightness == 1.:
                features = model.banks[r['id']]
            else:
                with Image.open(ROOT / 'data/pc08' / r['file']) as im:
                    features = model.encode(ImageEnhance.Brightness(im.convert('RGB')).enhance(brightness), r['polygon'])[0]
            raw = float(np.quantile(model.distances(features, bank)[0], .95))
            normalized = float(np.quantile(model.distances(normalize(features, dim=1), norm_bank)[0], .95))
            row = dict(id=r['id'], brightness=brightness, control=control, raw_p95=raw,
                       normalized_p95=normalized, seconds=time.perf_counter() - start)
            rows.append(row)
            print(row, flush=True)
    raw_threshold = max(r['raw_p95'] for r in rows if r['control'])
    norm_threshold = max(r['normalized_p95'] for r in rows if r['control'])
    for r in rows:
        r['raw_verdict'] = 'DEFECTO' if r['raw_p95'] > raw_threshold else 'OK'
        r['normalized_verdict'] = 'DEFECTO' if r['normalized_p95'] > norm_threshold else 'OK'
    failure = [r for r in rows if r['id'] == 'PC08_164']
    result = {'hypothesis': __doc__, 'runtime': model.runtime, 'source_model_sha256': model.sha256,
              'raw_threshold': raw_threshold, 'normalized_threshold': norm_threshold, 'rows': rows,
              'known_case_brightness_verdicts': {
                  'raw': [r['raw_verdict'] for r in failure],
                  'normalized': [r['normalized_verdict'] for r in failure]},
              'promoted': False,
              'decision': 'Conservar versión trazable. Sin etiquetas independientes no se puede concluir superioridad industrial.',
              'independent_test': False, 'industrial_accuracy': None}
    (ROOT / 'evidence/candidate_study.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print('Estudio finalizado. No se modificaron pesos ni política de producción.', flush=True)


if __name__ == '__main__':
    main()
