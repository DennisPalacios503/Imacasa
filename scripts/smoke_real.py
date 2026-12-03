"""Prueba real local: ejecuta pesos y banco, no una respuesta simulada."""
import json
import argparse
import os
import secrets
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import ROOT, create_app

os.environ.setdefault('API_USER', 'smoke')
os.environ.setdefault('API_PASSWORD', secrets.token_urlsafe(24))
auth = (os.environ['API_USER'], os.environ['API_PASSWORD'])
results = []
parser = argparse.ArgumentParser()
parser.add_argument('--quick', action='store_true', help='Solo PC08_159 para revisar arranque y contrato real')
args = parser.parse_args()
with TestClient(create_app()) as client:
    assert client.get('/health').json() == {'status': 'ok'}
    assert client.get('/info').status_code == 401
    metadata = client.get('/info', auth=auth).json()
    expected = json.loads((ROOT / 'evidence/kaggle_v2_resultados.json').read_text())
    for sample in (['159'] if args.quick else ['159', '162', '164']):
        path = ROOT / f'examples/PC08_{sample}.png'
        response = client.post('/predict', auth=auth, files={'file': (path.name, path.read_bytes(), 'image/png')})
        assert response.status_code == 200, response.text
        result = response.json()
        original = next(r for r in expected if r['id'] == 'PC08_' + sample and r['brightness'] == 1.)
        assert abs(result['anomaly_score'] - original['score_p95']) < .01, (result, original)
        assert result['region_source'] == 'alpha'
        results.append({'id': 'PC08_' + sample, 'kaggle_p95': original['score_p95'], **result})
        print(sample, result['verdict'], round(result['anomaly_score'], 5), result['inference_ms'], flush=True)
filename = 'local_real_smoke_quick.json' if args.quick else 'local_real_smoke.json'
Path(ROOT / 'evidence' / filename).write_text(json.dumps({'metadata': metadata, 'results': results}, indent=2), encoding='utf8')
