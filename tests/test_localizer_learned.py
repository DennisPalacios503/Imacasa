import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import localization

pytestmark = pytest.mark.learned
ROOT = Path(__file__).resolve().parent.parent
needs_weights = pytest.mark.skipif(not (ROOT / 'models/localizador_hoja.pt').exists(),
                                   reason='los pesos no están en el repositorio (.gitignore); se omite en CI')


@needs_weights
def test_checkpoint_matches_manifest_and_loads():
    manifest = json.loads((ROOT / 'models/localizador_hoja_manifest.json').read_text(encoding='utf8'))
    assert hashlib.sha256((ROOT / 'models/localizador_hoja.pt').read_bytes()).hexdigest() == manifest['sha256']
    model, config, sha = localization.load_localizer()
    assert sha == manifest['sha256'] and config['label'] == 'hoja'
    assert 'no garantiza generalización' in manifest['scope']


@needs_weights
def test_noise_image_is_rejected_not_reported_as_blade():
    rng = np.random.default_rng(0)
    noise = Image.fromarray(rng.integers(0, 255, (600, 800, 3), dtype=np.uint8))
    with pytest.raises(localization.CaptureRejected):
        localization.locate_surface(noise)


def test_missing_checkpoint_falls_back_to_geometric(monkeypatch):
    monkeypatch.setattr(localization, 'LOCALIZER_PATH', Path('/nonexistent.pt'))
    localization.load_localizer.cache_clear()
    assert localization.load_localizer() is None
    localization.load_localizer.cache_clear()
