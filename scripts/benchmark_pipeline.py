"""Mide la latencia del pipeline COMPLETO (decodificar -> localizador entrenado -> modelo -> clasificador).

Uso:  python -m scripts.benchmark_pipeline --device cuda --images examples/captura_cruda_DSC00437.jpg examples/captura_cruda_DSC00485.jpg
      python -m scripts.benchmark_pipeline --device cpu  --repeats 1
Escribe un archivo NUEVO en evidence/. No cambia modelos ni umbral. Pocas imágenes y repeticiones: no es una prueba estadística
ni de calidad, y no se extrapola a otra GPU/CPU.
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

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--images', nargs='+', default=['examples/captura_cruda_DSC00437.jpg',
                                                        'examples/captura_cruda_DSC00485.jpg'])
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    os.environ['DEVICE'] = args.device
    from app.localization import CaptureRejected, resolve_region
    from app.vision import VisionEngine
    engine = VisionEngine(ROOT / 'models/modelo_v2.pt')
    torch = engine.torch
    cuda = engine.device.type == 'cuda'

    def clock():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()

    records = []
    for name in args.images:
        path = ROOT / name
        raw = path.read_bytes()
        rows = []
        for run in range(args.repeats + 1):  # la primera es calentamiento y no se cuenta
            t0 = clock()
            image = Image.open(path)
            image.load()
            image = ImageOps.exif_transpose(image).convert('RGB')
            t1 = clock()
            try:
                surface, polygon, source, _ = resolve_region(image, None, 'auto')
            except CaptureRejected as exc:
                rows.append({'warmup': run == 0, 'rejected': str(exc)})
                break
            t2 = clock()
            result = engine.predict(surface, polygon)
            t3 = clock()
            rows.append({'warmup': run == 0, 'decode_ms': 1e3 * (t1 - t0), 'localize_ms': 1e3 * (t2 - t1),
                         'model_ms': 1e3 * (t3 - t2), 'total_ms': 1e3 * (t3 - t0), 'windows': result['windows'],
                         'verdict': result['verdict'], 'region_source': source})
        timed = [r for r in rows if not r['warmup'] and 'total_ms' in r]
        record = {'image': name, 'image_size': list(image.size), 'image_sha256': hashlib.sha256(raw).hexdigest(), 'rows': rows}
        if timed:
            record['median_total_ms'] = statistics.median(r['total_ms'] for r in timed)
            record['median_localize_ms'] = statistics.median(r['localize_ms'] for r in timed)
            record['median_model_ms'] = statistics.median(r['model_ms'] for r in timed)
            record['windows'] = timed[-1]['windows']
            record['verdict'] = timed[-1]['verdict']
            print(f"{name}: total {record['median_total_ms'] / 1000:.2f} s | localizador {record['median_localize_ms'] / 1000:.2f} s | "
                  f"modelo {record['median_model_ms'] / 1000:.2f} s | ventanas {record['windows']} | {record['verdict']}", flush=True)
        else:
            print(f'{name}: rechazada ({rows[-1].get("rejected")})', flush=True)
        records.append(record)
    smi = None
    if shutil.which('nvidia-smi'):
        smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
                             capture_output=True, text=True).stdout.strip()
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'runtime': engine.runtime, 'nvidia_smi': smi,
              'cuda_build': torch.version.cuda, 'python': platform.python_version(), 'platform': platform.platform(),
              'cpu_count': os.cpu_count(), 'torch_threads': torch.get_num_threads(), 'repeats': args.repeats,
              'verdict_source': engine.verdict_source, 'model_sha256': engine.sha256, 'records': records,
              'scope': 'Latencia del pipeline completo sin HTTP. Pocas imágenes y repeticiones; no mide calidad.'}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'evidence' / f'benchmark_pipeline_{engine.device.type}{("_" + args.tag) if args.tag else ""}_{stamp}.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print('Evidencia:', out)


if __name__ == '__main__':
    main()
