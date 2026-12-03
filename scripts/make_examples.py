"""Reconstruye los PNG de demo desde fotos y polígonos; la máscara es de superficie."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

from scripts.fit_model import ROOT, read_selection


def make_examples(output):
    if output.exists():
        raise ValueError('Usar una carpeta nueva para conservar los ejemplos originales.')
    items = read_selection(ROOT / 'data/pc08')
    output.mkdir(parents=True)
    provenance = []
    for row in items:
        if row['id'] not in {'PC08_159', 'PC08_162', 'PC08_164'}:
            continue
        with Image.open(ROOT / 'data/pc08' / row['file']) as original:
            image = original.convert('RGBA')
        mask = Image.new('L', image.size, 0)
        ImageDraw.Draw(mask).polygon([tuple(p) for p in row['polygon']], fill=255)
        image.putalpha(mask)
        path = output / (row['id'] + '.png')
        image.save(path)
        provenance.append({'id': row['id'], 'source': row['file'], 'source_sha256': row['sha256'],
                           'example': path.name, 'example_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                           'polygon': row['polygon'], 'mask': 'superficie manual, NO defecto',
                           'resized': False})
    (output / 'provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf8')
    print('Ejemplos reconstruidos desde fotografías verificadas.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/generated_examples')
    make_examples(parser.parse_args().output)
