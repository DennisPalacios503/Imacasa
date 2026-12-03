import io

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageEnhance

from app.localization import CaptureRejected, locate_blade
from tests.test_api import AUTH


def scene(kind='one'):
    im = Image.new('RGB', (600, 400), (20, 90, 160))
    draw = ImageDraw.Draw(im)
    if kind == 'one':
        draw.polygon([(70, 145), (510, 145), (525, 160), (500, 220), (90, 220), (70, 200)], fill=(140, 140, 140))
    elif kind == 'two':
        draw.rectangle((60, 60, 500, 130), fill=(140, 140, 140))
        draw.rectangle((60, 250, 500, 320), fill=(140, 140, 140))
    elif kind == 'edge':
        draw.rectangle((0, 145, 510, 220), fill=(140, 140, 140))
    elif kind == 'round':
        draw.ellipse((150, 80, 440, 340), fill=(140, 140, 140))
    elif kind == 'clipped':
        draw.rectangle((70, 145, 520, 220), fill=(255, 255, 255))
    return im


def encode(im):
    out = io.BytesIO()
    im.save(out, 'PNG')
    return out.getvalue()


def test_localization_is_geometric_and_preserves_pixels():
    im = scene()
    localized, info = locate_blade(im)
    mask = np.asarray(localized.getchannel('A')) > 0
    assert np.array_equal(np.asarray(localized.convert('RGB'))[mask], np.asarray(im)[mask])
    assert info['semantic_identity_verified'] is False
    assert info['windows'] >= 8 and info['coverage'] >= .65
    assert info['bbox'][0] > 0


@pytest.mark.parametrize('kind', ['empty', 'two', 'edge', 'round', 'clipped'])
def test_capture_rejections(kind):
    with pytest.raises(CaptureRejected):
        locate_blade(scene(kind))


def test_internal_marks_are_not_removed():
    im = scene()
    ImageDraw.Draw(im).rectangle((260, 165, 280, 190), fill=(20, 90, 160))
    localized, _ = locate_blade(im)
    assert localized.getpixel((270, 175))[3] == 255


@pytest.mark.parametrize('angle', [15, 45, 90])
def test_rotation_of_geometric_fixture(angle):
    _, metadata = locate_blade(scene().rotate(angle, expand=True, fillcolor=(20, 90, 160)))
    assert metadata['aspect_ratio'] > 3


@pytest.mark.parametrize('brightness', [.8, 1.2])
def test_uniform_brightness_of_geometric_fixture(brightness):
    _, metadata = locate_blade(ImageEnhance.Brightness(scene()).enhance(brightness))
    assert metadata['windows'] >= 8


def test_rejection_does_not_call_anomaly_model(client, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No inferir una captura rechazada')
    monkeypatch.setattr(client.app.state.engine, 'predict', forbidden)
    response = client.post('/predict', auth=AUTH, files={'file': ('empty.png', encode(scene('empty')))})
    assert response.status_code == 422
    assert response.json()['detail']['code'] == 'CAPTURE_NOT_INSPECTABLE'
    assert 'verdict' not in response.json()


def test_locate_endpoint_and_auto_pipeline(client):
    raw = encode(scene())
    assert client.post('/locate', files={'file': ('x.png', raw)}).status_code == 401
    preview = client.post('/locate', auth=AUTH, files={'file': ('x.png', raw)})
    assert preview.status_code == 200 and 'verdict' not in preview.json()
    response = client.post('/predict', auth=AUTH, files={'file': ('x.png', raw)})
    assert response.status_code == 200
    assert response.json()['region_source'] == 'automatic_controlled'
    assert response.json()['localization']['bbox'] == preview.json()['localization']['bbox']
    assert response.json()['mode'] == 'a' and 'detections' not in response.json()


def test_manual_requires_region(client):
    response = client.post('/predict', auth=AUTH, data={'region_mode': 'manual'},
                           files={'file': ('x.png', encode(scene()))})
    assert response.status_code == 422
