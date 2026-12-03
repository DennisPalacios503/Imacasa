"""Pruebas de la etapa 1 (localizador de hoja): forma de la red, rasterizado de etiquetas y guardado seguro."""
import json

import numpy as np
import torch

from app.localizer_net import Localizer, predict_probability
from scripts.train_localizer import dice_bce, image_id, iou, read_labelme


def test_network_output_shape_and_probability_map():
    model = Localizer().eval()
    rgb = np.random.RandomState(0).randint(0, 255, (90, 130, 3), dtype=np.uint8)
    prob = predict_probability(model, rgb, long_side=96)
    assert prob.shape == (90, 130) and prob.dtype == np.float32
    assert 0 <= prob.min() and prob.max() <= 1


def test_labelme_polygons_are_rasterized_and_other_labels_ignored(tmp_path):
    from PIL import Image
    Image.new('RGB', (100, 60), (10, 20, 30)).save(tmp_path / 'PC08_001_x.jpg')
    shapes = [{'label': 'hoja', 'shape_type': 'polygon', 'points': [[10, 10], [60, 10], [60, 40], [10, 40]]},
              {'label': 'defecto', 'shape_type': 'polygon', 'points': [[70, 10], [90, 10], [90, 50]]}]
    (tmp_path / 'PC08_001_x.json').write_text(json.dumps({'imagePath': 'PC08_001_x.jpg', 'imageHeight': 60,
                                                         'imageWidth': 100, 'shapes': shapes}))
    (path, mask), = read_labelme(tmp_path)
    assert image_id(path) == '001' and mask[20, 30] == 1 and mask[20, 80] == 0 and mask.sum() > 1000


def test_metrics_and_saved_checkpoint_loads_without_pickle_objects(tmp_path):
    a = np.zeros((10, 10), bool)
    a[:5] = True
    assert iou(a, a) == 1 and iou(a, ~a) == 0
    loss = dice_bce(torch.zeros(1, 1, 8, 8), torch.ones(1, 1, 8, 8))
    assert loss.item() > 0
    model = Localizer()
    torch.save({'state_dict': model.state_dict(), 'config': {'threshold': .5}}, tmp_path / 'm.pt')
    loaded = torch.load(tmp_path / 'm.pt', map_location='cpu', weights_only=True)
    assert Localizer().load_state_dict(loaded['state_dict']).missing_keys == []
