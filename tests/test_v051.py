"""Pruebas de v0.5.1: evidencia derivada, versión y flujo de operador sin selección manual."""
import re
from pathlib import Path

import numpy as np
from PIL import Image

from app.main import APP_VERSION, EXAMPLES
from tests.test_api import AUTH, photo

ROOT = Path(__file__).resolve().parents[1]


def test_every_listed_example_exists_and_is_served(client):
    for name in EXAMPLES:
        assert (ROOT / 'examples' / name).is_file(), name
        response = client.get('/examples/' + name, auth=AUTH)
        assert response.status_code == 200 and response.headers['content-type'] == 'image/png'
    assert client.get('/examples/derived_provenance.json', auth=AUTH).status_code == 404


def test_brightness_evidence_is_exact_derivation_of_164():
    from scripts.make_derived_examples import DERIVED, build
    with Image.open(DERIVED) as shipped, Image.open(ROOT / 'examples/PC08_164.png') as source:
        assert np.array_equal(np.asarray(shipped.convert('RGBA')), np.asarray(build()))
        assert np.array_equal(np.asarray(shipped.getchannel('A')), np.asarray(source.getchannel('A')))
        assert shipped.size == source.size == (1200, 1600)


def test_version_is_single_sourced(client):
    assert client.get('/info', auth=AUTH).json()['version'] == APP_VERSION
    body = client.post('/predict', auth=AUTH, files={'file': ('x.png', photo())}).json()
    assert body['application_version'] == APP_VERSION


def test_premasked_evidence_does_not_use_localizer(client, monkeypatch):
    import app.localization as localization

    def forbidden(*args, **kwargs):
        raise AssertionError('La evidencia con alfa no debe pasar por la localización automática')
    monkeypatch.setattr(localization, 'locate_blade', forbidden)
    raw = (ROOT / 'examples/PC08_164_brillo_0_8.png').read_bytes()
    response = client.post('/predict', auth=AUTH, files={'file': ('e.png', raw, 'image/png')})
    assert response.status_code == 200
    assert response.json()['region_source'] == 'alpha' and 'detections' not in response.json()


def test_operator_ui_has_no_manual_region_flow():
    script = (ROOT / 'app/static/ui.js').read_text(encoding='utf8')
    page = (ROOT / 'app/static/index.html').read_text(encoding='utf8')
    assert not re.search(r"append\(\s*'roi'", script)
    assert "append('region_mode', 'auto')" in script
    assert 'polígono' not in page.lower() and 'selecciona' not in page.lower()


def test_rejected_capture_is_never_rendered_as_a_verdict():
    script = (ROOT / 'app/static/ui.js').read_text(encoding='utf8')
    assert "setResult('Repetir captura', 'retry')" in script
    assert re.search(r"function failure[\s\S]*?setResult\('Repetir captura'", script)
