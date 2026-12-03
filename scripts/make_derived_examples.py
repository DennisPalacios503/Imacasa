"""Verifica (o reconstruye en una carpeta nueva) la evidencia derivada PC08_164 con brillo x0.8.

La variante se obtiene del PNG PC08_164.png multiplicando el brillo del RGB por 0.8 y conservando
exactamente su canal alfa. Es la misma operación que usaron los controles de brillo del ajuste.
No cambia modelo, umbral ni máscara. No es una nueva fotografía ni un defecto confirmado.

Uso: python -m scripts.make_derived_examples            # solo comprueba el archivo incluido
     python -m scripts.make_derived_examples --output runs/derived   # además lo reconstruye
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'examples/PC08_164.png'
DERIVED = ROOT / 'examples/PC08_164_brillo_0_8.png'


def build():
    with Image.open(SOURCE) as source:
        alpha = source.getchannel('A')
        dark = ImageEnhance.Brightness(source.convert('RGB')).enhance(0.8)
    dark.putalpha(alpha)
    return dark


def main(output=None):
    rebuilt = build()
    with Image.open(DERIVED) as shipped:
        same = np.array_equal(np.asarray(shipped.convert('RGBA')), np.asarray(rebuilt))
    if not same:
        raise SystemExit('El PNG incluido NO coincide pixel a pixel con la reconstrucción.')
    print('Coincide pixel a pixel con la reconstrucción desde PC08_164.png.')
    print('sha256 archivo incluido:', hashlib.sha256(DERIVED.read_bytes()).hexdigest())
    if output:
        output.mkdir(parents=True, exist_ok=False)
        rebuilt.save(output / DERIVED.name)
        (output / 'derived_provenance.json').write_text(json.dumps({
            'example': DERIVED.name, 'source_example': SOURCE.name,
            'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            'operation': 'ImageEnhance.Brightness(RGB).enhance(0.8); alfa sin cambios'}, indent=2), encoding='utf8')
        print('Reconstruido en', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=None)
    main(parser.parse_args().output)
