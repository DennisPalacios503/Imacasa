"""Prueba real de integración automática. Separa composiciones y fotos originales."""
import json
import os
import secrets
import time

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.main import ROOT, create_app
from app.localization import PROFILE, PROFILE_SHA256, locate_blade
from scripts.fit_model import read_selection


def main():
    os.environ.setdefault('API_USER', 'capture-test')
    os.environ.setdefault('API_PASSWORD', secrets.token_urlsafe(24))
    auth = (os.environ['API_USER'], os.environ['API_PASSWORD'])
    items = read_selection(ROOT / 'data/pc08')
    results = []
    previous = json.loads((ROOT / 'evidence/evaluation_real.json').read_text(encoding='utf8'))['results']
    with TestClient(create_app()) as client:
        for sample in ['159', '162', '164']:
            path = ROOT / 'examples' / f'auto_PC08_{sample}.png'
            raw = path.read_bytes()
            start = time.perf_counter()
            response = client.post('/predict', auth=auth, files={'file': ('unknown_capture.png', raw, 'image/png')})
            row = {'id': 'PC08_' + sample, 'synthetic_background': True, 'status': response.status_code,
                   'elapsed_ms': (time.perf_counter() - start) * 1000, 'response': response.json()}
            if sample in ['159', '162']:
                assert response.status_code == 200, response.text
                body = response.json()
                assert body['region_source'] == 'automatic_controlled' and body['mode'] == 'a'
                assert 'detections' not in body
                reference = next(r for r in previous if r['id'] == row['id'])
                row['difference_from_manual_score'] = abs(body['anomaly_score'] - reference['anomaly_score'])
                assert row['difference_from_manual_score'] < .01
                with Image.open(path) as im:
                    localized, _ = locate_blade(im)
                item = next(r for r in items if r['id'] == row['id'])
                expected = Image.new('L', localized.size, 0)
                ImageDraw.Draw(expected).polygon([tuple(p) for p in item['polygon']], fill=255)
                a = np.asarray(localized.getchannel('A')) > 0
                b = np.asarray(expected) > 0
                row['construction_mask_iou'] = float((a & b).sum() / (a | b).sum())
            else:
                assert response.status_code == 422 and response.json()['detail']['code'] == 'CAPTURE_NOT_INSPECTABLE'
            results.append(row)
            print(row['id'], row['status'], row['response'].get('verdict', 'NOT_INSPECTABLE'), flush=True)
        original_results = []
        for item in items:
            raw = (ROOT / 'data/pc08' / item['file']).read_bytes()
            response = client.post('/predict', auth=auth, files={'file': ('original.jpg', raw, 'image/jpeg')})
            original_results.append({'id': item['id'], 'status': response.status_code, 'response': response.json()})
        assert all(r['status'] == 422 for r in original_results), 'Revisar aceptación inesperada en fondo no controlado.'
        metadata = client.get('/info', auth=auth).json()
    result = {'profile': PROFILE, 'profile_sha256': PROFILE_SHA256, 'metadata': metadata,
              'compositions': results, 'uncontrolled_original_photos': original_results,
              'real_controlled_station_photos': 0,
              'scope': 'Integración y geometría verificadas con composiciones; no evaluación de identidad semántica ni validación de planta.',
              'industrial_validation': False, 'model_weights_changed': False, 'threshold_changed': False}
    (ROOT / 'evidence/automatic_capture_results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
