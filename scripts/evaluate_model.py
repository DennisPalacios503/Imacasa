"""Evaluación real reproducible; sin accuracy ni etiquetas industriales inventadas."""
import argparse
import hashlib
import json
import os
import secrets
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import ROOT, create_app
from scripts.fit_model import read_selection


def evaluate(output):
    os.environ.setdefault('API_USER', 'evaluation')
    os.environ.setdefault('API_PASSWORD', secrets.token_urlsafe(24))
    auth = (os.environ['API_USER'], os.environ['API_PASSWORD'])
    items = read_selection(ROOT / 'data/pc08')
    baseline = json.loads((ROOT / 'evidence/kaggle_v2_resultados.json').read_text())
    rows = []
    with TestClient(create_app()) as client:
        assert client.get('/health').status_code == 200
        assert client.get('/info').status_code == 401
        metadata = client.get('/info', auth=auth).json()
        for r in items:
            if r['role'] == 'referencia':
                continue
            raw = (ROOT / 'data/pc08' / r['file']).read_bytes()
            response = client.post('/predict', auth=auth, data={'roi': json.dumps(r['polygon']), 'evidence': 'true'},
                                   files={'file': ('arbitrary_name.jpg', raw, 'image/jpeg')})
            assert response.status_code == 200, response.text
            body = response.json()
            evidence = body['window_evidence']
            assert len(evidence) == body['windows']
            assert abs(float(np.quantile([v['distance'] for v in evidence], .95)) - body['anomaly_score']) < 1e-6
            assert body['image_sha256'] == hashlib.sha256(raw).hexdigest()
            expected = next(v for v in baseline if v['id'] == r['id'] and v['brightness'] == 1.)
            delta = abs(body['anomaly_score'] - expected['score_p95'])
            assert delta < .01, (r['id'], delta)
            rows.append({'id': r['id'], 'source': r['file'], 'kaggle_p95': expected['score_p95'],
                         'difference': delta, **body})
            print(r['id'], body['verdict'], body['anomaly_score'], body['inference_ms'], flush=True)
        # Mismo contenido con nombre contrario: ejecutar de nuevo; no reutilizar respuesta.
        r = next(v for v in items if v['id'] == 'PC08_159')
        raw = (ROOT / 'data/pc08' / r['file']).read_bytes()
        renamed = client.post('/predict', auth=auth, data={'roi': json.dumps(r['polygon'])},
                              files={'file': ('DEFECTO_CONFIRMADO_999.jpg', raw, 'image/jpeg')}).json()
        first = next(v for v in rows if v['id'] == r['id'])
        assert abs(renamed['anomaly_score'] - first['anomaly_score']) < 1e-5
        # Ablación del banco: las mismas características frente a referencias distintas.
        engine = client.app.state.engine
        with Image.open(ROOT / 'data/pc08' / r['file']) as im:
            features, _, _, _ = engine.encode(im, r['polygon'])
        per_bank = {k: float(np.quantile(engine.distances(features, bank)[0], .95))
                    for k, bank in engine.banks.items()}
        assert abs(per_bank['PC08_141'] - per_bank['PC08_157']) > 1e-5
        result = {'timestamp_unix': time.time(), 'metadata': metadata, 'results': rows,
                  'filename_invariance': {'passed': True, 'renamed_score': renamed['anomaly_score']},
                  'reference_bank_ablation': per_bank,
                  'interpretation': 'Consistencia computacional y dependencia del banco, no exactitud industrial.',
                  'industrial_metrics': None, 'independent_test': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'evidence/evaluation_real.json')
    args = parser.parse_args()
    evaluate(args.output)
