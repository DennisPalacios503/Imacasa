import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.main import create_app
from app.vision import THRESHOLD, confidence_index, prepare_region, select_device, verdict, window_boxes


class ContractEngine:
    """Doble exclusivo de pruebas de contrato; producción siempre carga VisionEngine."""
    sha256 = 'test-only'

    def predict(self, image, polygon=None, include_evidence=False):
        _, mask = prepare_region(image, polygon)
        boxes = window_boxes(mask)
        return dict(verdict='OK', confidence=.6, anomaly_score=.9, threshold=THRESHOLD,
                    windows=len(boxes), region_coverage=.9)


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv('API_USER', 'tester')
    monkeypatch.setenv('API_PASSWORD', 'temporary-test-password')
    monkeypatch.setenv('LOG_DIR', str(tmp_path))
    with TestClient(create_app(ContractEngine())) as c:
        yield c


def photo():
    raw = io.BytesIO()
    im = Image.new('RGB', (400, 200), (20, 90, 160))
    ImageDraw.Draw(im).rectangle((40, 65, 360, 135), fill=(140, 140, 140))
    im.save(raw, 'PNG')
    return raw.getvalue()


AUTH = ('tester', 'temporary-test-password')


def test_health_and_auth(client):
    assert client.get('/health').json() == {'status': 'ok'}
    assert client.get('/info').status_code == 401
    assert client.get('/info', auth=('tester', 'wrong')).status_code == 401
    response = client.get('/info', auth=AUTH)
    assert response.status_code == 200 and response.json()['mode'] == 'a'
    assert client.post('/predict', files={'file': ('x.png', photo())}).status_code == 401


def test_predict_contract_and_logging(client, tmp_path):
    response = client.post('/predict', auth=AUTH, files={'file': ('x.png', photo())})
    assert response.status_code == 200
    body = response.json()
    assert body['image_size'] == [400, 200]
    assert body['verdict'] in {'OK', 'DEFECTO'}
    assert 0 <= body['confidence'] <= 1 and body['inference_ms'] >= 0
    assert 'detections' not in body and body['industrial_validation'] is False
    logs = [json.loads(s) for s in (tmp_path / 'predictions.jsonl').read_text().splitlines()]
    assert logs[-1]['request_id'] == body['request_id']
    assert 'password' not in logs[-1] and 'image_sha256' in logs[-1]


@pytest.mark.parametrize('region', ['null', '[1,2]', '[[0,0],[2,2]]', '[[0,0],[400,0],[50,50]]', 'invalid'])
def test_bad_region(client, region):
    assert client.post('/predict', auth=AUTH, files={'file': ('x.png', photo())}, data={'roi': region}).status_code == 422


def test_bad_image(client):
    assert client.post('/predict', auth=AUTH, files={'file': ('x.png', b'not an image')}).status_code == 422
    assert client.post('/predict', auth=AUTH).status_code == 422


def test_alpha_and_manual_mask():
    image = Image.new('RGBA', (96, 96), (50, 50, 50, 0))
    with pytest.raises(ValueError):
        prepare_region(image)
    image = image.convert('RGB')
    _, mask = prepare_region(image, [[0, 0], [60, 0], [60, 60], [0, 60]])
    assert mask.sum() == 61 * 61 and window_boxes(mask)


def test_threshold_and_confidence():
    assert verdict(THRESHOLD) == 'OK'
    assert verdict(THRESHOLD + .01) == 'DEFECTO'
    assert confidence_index(THRESHOLD) == .5
    for value in [float('nan'), float('inf'), -1]:
        with pytest.raises(ValueError):
            verdict(value)


def test_device_selection():
    assert select_device('auto', False) == 'cpu'
    assert select_device('auto', True) == 'cuda'
    assert select_device('cpu', True) == 'cpu'
    assert select_device('cuda', True) == 'cuda'
    with pytest.raises(RuntimeError):
        select_device('cuda', False)
    with pytest.raises(ValueError):
        select_device('unknown', True)


def test_example_allowlist(client):
    assert client.get('/examples/anything.png', auth=AUTH).status_code == 404
    assert client.get('/examples/PC08_159.png', auth=AUTH).status_code == 200


def test_requires_credentials(monkeypatch):
    monkeypatch.delenv('API_USER', raising=False)
    monkeypatch.delenv('API_PASSWORD', raising=False)
    with pytest.raises(RuntimeError):
        with TestClient(create_app(ContractEngine())):
            pass


def test_response_has_policy_and_review(client):
    response = client.post('/predict', auth=AUTH, files={'file': ('anything.jpg', photo())})
    body = response.json()
    assert body['policy_sha256'] == 'test-only'
    assert body['review_reasons'] and 'window_evidence' not in body
    assert 'detections' not in body


def test_static_script_and_method(client):
    response = client.get('/ui.js')
    assert response.status_code == 200
    assert 'javascript' in response.headers['content-type']
    assert client.get('/predict', auth=AUTH).status_code == 405


def test_empty_and_unsupported_image(client):
    assert client.post('/predict', auth=AUTH, files={'file': ('x.png', b'')}).status_code == 422
    raw = io.BytesIO()
    Image.new('RGB', (96, 96)).save(raw, 'BMP')
    assert client.post('/predict', auth=AUTH, files={'file': ('x.bmp', raw.getvalue())}).status_code == 422


def test_all_transparent_palette_rejected(client):
    raw = io.BytesIO()
    im = Image.new('P', (96, 96), 0)
    im.save(raw, 'PNG', transparency=0)
    assert client.post('/predict', auth=AUTH, files={'file': ('x.png', raw.getvalue())}).status_code == 422


def test_fit_rejects_modified_data(tmp_path):
    from scripts.fit_model import read_selection
    (tmp_path / 'seleccion.json').write_text(json.dumps([{'id': 'x', 'file': 'x.jpg', 'sha256': 'wrong'}]))
    (tmp_path / 'x.jpg').write_bytes(b'changed')
    with pytest.raises(ValueError, match='modificada'):
        read_selection(tmp_path)


def test_fit_rejects_path_escape(tmp_path):
    from scripts.fit_model import read_selection
    (tmp_path / 'seleccion.json').write_text(json.dumps([{'id': 'x', 'file': '../outside.jpg', 'sha256': 'x'}]))
    with pytest.raises(ValueError, match='fuera'):
        read_selection(tmp_path)

