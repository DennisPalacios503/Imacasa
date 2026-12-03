"""Compara disposición original y explícita; mismo modelo e imagen, orden alternado."""
import argparse
import json
import statistics
import time
from pathlib import Path

from PIL import Image

from app.vision import VisionEngine

ROOT = Path(__file__).resolve().parents[1]


def benchmark(repeats):
    model = VisionEngine(ROOT / 'models/modelo_v2.pt')
    torch = model.torch
    im = Image.open(ROOT / 'examples/PC08_159.png').convert('RGBA')
    rows = []
    for repetition in range(repeats + 1):
        for layout in (['legacy', 'channels_last'] if repetition % 2 == 0 else ['channels_last', 'legacy']):
            model.memory_format = torch.contiguous_format if layout == 'legacy' else torch.channels_last
            model.net.to(memory_format=model.memory_format)
            if model.device.type == 'cuda':
                torch.cuda.synchronize()
            start = time.perf_counter()
            result = model.predict(im)
            if model.device.type == 'cuda':
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            row = {'layout': layout, 'warmup': repetition == 0, 'seconds': elapsed,
                   'score': result['anomaly_score'], 'verdict': result['verdict']}
            rows.append(row)
            print(row, flush=True)
    medians = {layout: statistics.median(r['seconds'] for r in rows if r['layout'] == layout and not r['warmup'])
               for layout in ['legacy', 'channels_last']}
    result = {'runtime': model.runtime, 'sample': 'PC08_159', 'rows': rows, 'median_seconds': medians,
              'relative_reduction': 1 - medians['channels_last'] / medians['legacy'],
              'max_score_difference': max(r['score'] for r in rows) - min(r['score'] for r in rows),
              'scope': 'Un equipo y una imagen; no extrapolar a planta, GPU u otras imágenes.'}
    (ROOT / 'evidence/runtime_comparison.json').write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats', type=int, choices=range(1, 11), default=3)
    benchmark(parser.parse_args().repeats)
