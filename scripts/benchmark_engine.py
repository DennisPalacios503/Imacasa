"""Mide el motor por etapas, sin HTTP, para comparar CPU y GPU (p. ej. Kaggle T4) con el mismo checkpoint.

Uso:  python -m scripts.benchmark_engine --device cuda --repeats 5
      python -m scripts.benchmark_engine --device cpu  --repeats 3
Etapas: decodificación, localización (OpenCV, CPU), extracción de características (ventanas + red),
distancias al banco y p95. Se excluye un calentamiento por imagen. Con GPU se sincroniza antes de medir.
Escribe un archivo NUEVO en evidence/ (nunca sobrescribe). No cambia modelo ni umbral y no mide calidad:
solo latencia y coincidencia de puntuaciones con la referencia documentada.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = {'auto_PC08_159.png': 1.06519258, 'auto_PC08_162.png': 1.33704603}  # evidence/kaggle_v2_resultados.json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--images', nargs='+', default=list(REFERENCE))
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    os.environ['DEVICE'] = args.device
    from app.localization import locate_blade
    from app.vision import VisionEngine
    engine = VisionEngine(ROOT / 'models/modelo_v2.pt')
    torch = engine.torch
    cuda = engine.device.type == 'cuda'

    def sync():
        if cuda:
            torch.cuda.synchronize()

    def clock():
        sync()
        return time.perf_counter()

    records = []
    for name in args.images:
        path = ROOT / 'examples' / name
        raw = path.read_bytes()
        rows = []
        for run in range(args.repeats + 1):
            t0 = clock()
            image = Image.open(path)
            image.load()
            t1 = clock()
            surface, _ = locate_blade(image)
            t2 = clock()
            embeddings, boxes, mask, covered = engine.encode(surface)
            t3 = clock()
            distances, _ = engine.distances(embeddings)
            score = float(np.quantile(distances, .95))
            t4 = clock()
            rows.append({'warmup': run == 0, 'decode_ms': 1e3 * (t1 - t0), 'localize_ms': 1e3 * (t2 - t1),
                         'encode_ms': 1e3 * (t3 - t2), 'distance_ms': 1e3 * (t4 - t3), 'total_ms': 1e3 * (t4 - t0),
                         'score': score, 'windows': len(boxes)})
        timed = [r for r in rows if not r['warmup']]
        stage = {k: {'median': statistics.median(r[k] for r in timed), 'min': min(r[k] for r in timed),
                     'max': max(r[k] for r in timed)} for k in ['decode_ms', 'localize_ms', 'encode_ms', 'distance_ms', 'total_ms']}
        ref = REFERENCE.get(name)
        records.append({'image': name, 'image_sha256': hashlib.sha256(raw).hexdigest(), 'stages': stage, 'rows': rows,
                        'score': timed[-1]['score'], 'verdict': 'DEFECTO' if timed[-1]['score'] > engine.threshold else 'OK',
                        'reference_score': ref, 'abs_diff_vs_reference': None if ref is None else abs(timed[-1]['score'] - ref),
                        'matches_reference_within_0.01': None if ref is None else abs(timed[-1]['score'] - ref) < .01})
        print(name, 'mediana total ms:', round(stage['total_ms']['median'], 1), 'encode:', round(stage['encode_ms']['median'], 1),
              'score:', round(timed[-1]['score'], 6), flush=True)
    smi = None
    if shutil.which('nvidia-smi'):
        smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'runtime': engine.runtime, 'nvidia_smi': smi,
              'cuda_build': torch.version.cuda, 'python': platform.python_version(), 'platform': platform.platform(),
              'cpu_count': os.cpu_count(), 'torch_threads': torch.get_num_threads(),
              'peak_cuda_memory_mb': round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
              'model_sha256': engine.sha256, 'policy_sha256': engine.policy_sha256, 'threshold': engine.threshold,
              'repeats': args.repeats, 'records': records,
              'scope': 'Latencia del motor por etapas, sin HTTP. Pocas imágenes y repeticiones: no es una prueba estadística, '
                       'ni de calidad, ni extrapolable a otra GPU/CPU. Umbral y pesos sin cambios.'}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'evidence' / f'benchmark_engine_{engine.device.type}{("_" + args.tag) if args.tag else ""}_{stamp}.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print('Evidencia:', out)


if __name__ == '__main__':
    main()
