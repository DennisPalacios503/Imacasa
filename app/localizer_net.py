"""Red de la etapa 1: segmenta la superficie de la hoja (binaria). No clasifica defectos.

Cuerpo = WideResNet50-2 (pesos ImageNet del checkpoint existente o de torchvision) + cabeza ligera con
saltos de layer1/layer2/layer3. El mismo módulo se usa para entrenar (scripts/train_localizer.py) y para
inferir, así el preprocesamiento no puede divergir.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Localizer(nn.Module):
    def __init__(self, backbone_state=None):
        super().__init__()
        from torchvision.models import wide_resnet50_2
        from torchvision.models.feature_extraction import create_feature_extractor
        self.body = create_feature_extractor(wide_resnet50_2(weights=None),
                                             return_nodes={'layer1': 'l1', 'layer2': 'l2', 'layer3': 'l3'})
        if backbone_state is not None:
            missing = self.body.load_state_dict(backbone_state, strict=False)
            if missing.missing_keys:
                raise ValueError('Pesos de cuerpo incompletos: ' + ', '.join(missing.missing_keys[:5]))
        self.p1, self.p2, self.p3 = nn.Conv2d(256, 64, 1), nn.Conv2d(512, 128, 1), nn.Conv2d(1024, 128, 1)
        self.mid = nn.Sequential(nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.out = nn.Sequential(nn.Conv2d(128 + 64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                 nn.Conv2d(64, 1, 1))
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.body.eval()  # BN del cuerpo congelada: lotes pequeños
        return self

    def forward(self, x):
        f = self.body((x - self.mean) / self.std)
        b = F.interpolate(self.p3(f['l3']), size=f['l2'].shape[-2:], mode='bilinear', align_corners=False)
        m = self.mid(self.p2(f['l2']) + b)
        m = F.interpolate(m, size=f['l1'].shape[-2:], mode='bilinear', align_corners=False)
        y = self.out(torch.cat([m, self.p1(f['l1'])], dim=1))
        return F.interpolate(y, size=x.shape[-2:], mode='bilinear', align_corners=False)


def predict_probability(model, rgb, long_side=1024, device='cpu'):
    """rgb: uint8 HxWx3. Devuelve probabilidad HxW (float32) a la resolución original."""
    import cv2
    h, w = rgb.shape[:2]
    scale = long_side / max(h, w)
    nh, nw = max(32, round(h * scale)), max(32, round(w * scale))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    ph, pw = (-nh) % 32, (-nw) % 32
    x = torch.from_numpy(np.pad(small, ((0, ph), (0, pw), (0, 0)), mode='edge')).permute(2, 0, 1)[None].float() / 255
    with torch.inference_mode():
        p = torch.sigmoid(model(x.to(device)))[0, 0, :nh, :nw].float().cpu().numpy()
    return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)
