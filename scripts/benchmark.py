"""Mide una muestra en el servicio real ya iniciado, sin guardar credenciales."""
import argparse
import getpass
import json
import statistics
import time
from pathlib import Path

import httpx

parser = argparse.ArgumentParser()
parser.add_argument('--url', default='http://127.0.0.1:8000')
parser.add_argument('--user', required=True)
parser.add_argument('--image', default='examples/auto_PC08_159.png')
parser.add_argument('--repeats', type=int, default=5)
parser.add_argument('--output', default='evidence/benchmark.json')
args = parser.parse_args()
if not 1 <= args.repeats <= 30:
    parser.error('repeats debe estar entre 1 y 30')
password = getpass.getpass('Contraseña del servicio: ')
image = Path(args.image)
raw = image.read_bytes()
records = []
with httpx.Client(base_url=args.url, auth=(args.user, password), timeout=300) as client:
    info = client.get('/info')
    info.raise_for_status()
    for run in range(args.repeats + 1):
        started = time.perf_counter()
        result = client.post('/predict', files={'file': (image.name, raw)})
        result.raise_for_status()
        records.append({'warmup': run == 0, 'end_to_end_ms': (time.perf_counter() - started) * 1000,
                        'prediction': result.json()})
times = [r['end_to_end_ms'] for r in records if not r['warmup']]
output = {'info': info.json(), 'image': image.name, 'repeats': args.repeats,
          'median_end_to_end_ms': statistics.median(times), 'min_ms': min(times), 'max_ms': max(times),
          'records': records, 'note': 'Una imagen repetida; benchmark de latencia, no prueba de calidad.'}
path = Path(args.output)
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf8')
print('Mediana extremo a extremo:', round(output['median_end_to_end_ms'], 2), 'ms. Evidencia:', path)
