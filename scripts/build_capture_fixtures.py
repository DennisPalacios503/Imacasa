"""Composiciones de prueba, NO fotografías reales de una estación controlada.

Conservan píxeles de las superficies seleccionadas; sustituyen el fondo y eliminan
el canal alfa. La localización posterior solo recibe RGB, no la máscara de origen.
"""
import hashlib
import json

from PIL import Image, ImageDraw

from scripts.fit_model import ROOT, read_selection


def build():
    provenance = []
    for r in read_selection(ROOT / 'data/pc08'):
        if r['id'] not in {'PC08_159', 'PC08_162', 'PC08_164'}:
            continue
        with Image.open(ROOT / 'data/pc08' / r['file']) as source:
            rgb = source.convert('RGB')
        mask = Image.new('L', rgb.size, 0)
        ImageDraw.Draw(mask).polygon([tuple(p) for p in r['polygon']], fill=255)
        background = Image.new('RGB', rgb.size, (20, 90, 160))
        composed = Image.composite(rgb, background, mask)
        path = ROOT / 'examples' / ('auto_' + r['id'] + '.png')
        composed.save(path)
        provenance.append({'file': path.name, 'source': r['file'], 'source_sha256': r['sha256'],
                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'synthetic_background': True,
                           'original_surface_pixels_preserved': True, 'alpha_channel': False,
                           'warning': 'Composición hecha con polígono manual previo. No demuestra segmentación en planta.'})
    (ROOT / 'examples/automatic_provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding='utf8')


if __name__ == '__main__':
    build()
