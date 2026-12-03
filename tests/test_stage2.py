from pathlib import Path

import numpy as np
import pytest
import torch

from app.defect_head import DefectHead
from scripts.synthetic_defects import KINDS, add_defects, window_labels


def blade():
    rgb = np.full((300, 400, 3), 120, np.uint8)
    mask = np.zeros((300, 400), bool)
    mask[100:200, 40:360] = True
    return rgb, mask


@pytest.mark.parametrize('seed', range(5))
def test_synthetic_defects_stay_inside_blade_and_change_pixels(seed):
    rgb, mask = blade()
    out, defect, listed = add_defects(rgb, mask, np.random.default_rng(seed), count=4)
    assert out.shape == rgb.shape and out.dtype == np.uint8
    assert not defect[~mask].any(), 'un defecto salió de la hoja'
    assert (out[~mask] == rgb[~mask]).all(), 'se modificaron píxeles fuera de la hoja'
    assert listed and set(d['tipo'] for d in listed) <= set(KINDS)
    assert (out[defect] != rgb[defect]).any()


def test_window_labels_positive_negative_and_ambiguous():
    defect = np.zeros((200, 200), bool)
    defect[0:30, 0:30] = True
    boxes = [(0, 0), (100, 100), (29, 0)]  # el último solo roza una columna: 30 px < 2 % de la ventana
    assert window_labels(boxes, defect) == [1, 0, -1]


def test_head_scores_and_rejects_wrong_dimension(tmp_path):
    weight = torch.zeros(1536)
    weight[0] = 5.0
    head = DefectHead(weight, torch.tensor(0.0), torch.zeros(1536), torch.ones(1536),
                      {'input_dim': 1536, 'top_k': 2, 'piece_threshold': 0.5})
    clean, flagged = torch.zeros(10, 1536), torch.zeros(10, 1536)
    flagged[:3, 0] = 4.0
    assert head.piece_score(head.window_probabilities(clean)) == pytest.approx(0.5)
    assert head.piece_score(head.window_probabilities(flagged)) > 0.99
    path = tmp_path / 'bad.pt'
    torch.save({'state_dict': {'weight': torch.zeros(10), 'bias': torch.zeros(1), 'mean': torch.zeros(10), 'std': torch.ones(10)},
                'config': {'input_dim': 10, 'top_k': 1, 'piece_threshold': 0.5}}, path)
    with pytest.raises(ValueError):
        DefectHead.load(path)


def test_head_roundtrip_through_checkpoint(tmp_path):
    path = tmp_path / 'h.pt'
    torch.save({'state_dict': {'weight': torch.ones(1536) * 0.01, 'bias': torch.zeros(1), 'mean': torch.zeros(1536),
                               'std': torch.ones(1536)}, 'config': {'input_dim': 1536, 'top_k': 3, 'piece_threshold': 0.4}}, path)
    head = DefectHead.load(path)
    assert head.threshold == 0.4 and len(head.sha256) == 64
    assert 0 < head.piece_score(head.window_probabilities(torch.randn(8, 1536))) < 1


def test_raw_examples_match_their_provenance():
    import hashlib
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / 'examples'
    info = json.loads((root / 'raw_provenance.json').read_text(encoding='utf8'))
    assert len(info['archivos']) == 3
    for item in info['archivos']:
        assert hashlib.sha256((root / item['example']).read_bytes()).hexdigest() == item['sha256']


@pytest.mark.skipif(not (Path(__file__).resolve().parent.parent / 'models/clasificador_defectos.pt').exists(),
                    reason='los pesos no están en el repositorio (.gitignore); se omite en CI')
def test_trained_classifier_matches_manifest_and_synthetic_example_provenance():
    import hashlib
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / 'models/clasificador_defectos_manifest.json').read_text(encoding='utf8'))
    assert hashlib.sha256((root / 'models/clasificador_defectos.pt').read_bytes()).hexdigest() == manifest['sha256']
    assert 'sintéticos' in manifest['scope']
    head = DefectHead.load(root / 'models/clasificador_defectos.pt')
    assert head.sha256 == manifest['sha256'] and head.config['input_dim'] == 1536
    info = json.loads((root / 'examples/sintetico_DSC00437_defectos.json').read_text(encoding='utf8'))
    assert hashlib.sha256((root / 'examples' / info['output']).read_bytes()).hexdigest() == info['output_sha256']
    assert 'no son defectos reales' in info['aviso']
