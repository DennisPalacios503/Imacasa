"""Etapa 2: clasificador de ventanas (regresión logística sobre las características de 1536 dimensiones).

Entrenado con defectos SINTÉTICOS (ver scripts/synthetic_defects.py): demuestra el mecanismo, no mide
desempeño sobre defectos reales de IMACASA. El mismo módulo sirve para entrenar y para inferir.
"""
import hashlib
from pathlib import Path


class DefectHead:
    def __init__(self, weight, bias, mean, std, config, sha256='sin-archivo'):
        self.weight, self.bias, self.mean, self.std = weight, bias, mean, std
        self.config, self.sha256 = config, sha256

    @property
    def threshold(self):
        return float(self.config['piece_threshold'])

    @classmethod
    def load(cls, path, device='cpu'):
        import torch
        path = Path(path)
        raw = path.read_bytes()
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        sd, config = checkpoint['state_dict'], checkpoint['config']
        if config.get('input_dim') != 1536 or sd['weight'].shape != (1536,):
            raise ValueError('Clasificador incompatible con las características de 1536 dimensiones.')
        return cls(sd['weight'].to(device), sd['bias'].to(device), sd['mean'].to(device), sd['std'].to(device),
                   config, hashlib.sha256(raw).hexdigest())

    def window_probabilities(self, embeddings):
        import torch
        return torch.sigmoid(((embeddings - self.mean) / self.std) @ self.weight + self.bias)

    def piece_score(self, probabilities):
        import torch
        k = min(int(self.config['top_k']), len(probabilities))
        return float(torch.topk(probabilities, k).values.mean())
