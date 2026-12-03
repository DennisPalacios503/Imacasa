"""Genera una captura con defectos SINTÉTICOS inyectados sobre una foto real del repositorio.

Sirve para mostrar el mecanismo de la etapa 2 con un caso reproducible. NO es un defecto real de IMACASA.
Uso: python -m scripts.make_synthetic_example --source examples/captura_cruda_DSC00437.jpg --seed 1 --count 3 --output examples/sintetico_DSC00437_defectos.png
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from app import localization
from scripts.synthetic_defects import add_defects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--count', type=int, default=3)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    if a.output.exists():
        raise SystemExit('La salida ya existe: no se sobrescribe.')
    photo = Image.open(a.source).convert('RGB')
    localized, meta = localization.locate_blade_learned(photo)
    mask = np.asarray(localized.getchannel('A')) > 127
    out, defect, listed = add_defects(np.asarray(photo), mask, np.random.default_rng(a.seed), count=a.count)
    Image.fromarray(out).save(a.output)
    info = {'source': a.source.name, 'source_sha256': hashlib.sha256(a.source.read_bytes()).hexdigest(), 'seed': a.seed,
            'count': a.count, 'defectos': listed, 'output': a.output.name, 'output_sha256': hashlib.sha256(a.output.read_bytes()).hexdigest(),
            'aviso': 'Defectos sintéticos dibujados por el equipo; no son defectos reales de IMACASA.'}
    a.output.with_suffix('.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
