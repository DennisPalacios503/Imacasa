"""Diagnóstico reproducible; no modifica ni descarga nada."""
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
result = {'python': sys.version, 'system': platform.platform(), 'architecture': platform.machine(),
          'docker_cli': bool(shutil.which('docker')), 'packages': {}}
for package in ['torch', 'torchvision', 'fastapi', 'pillow', 'numpy', 'opencv-python-headless']:
    try:
        result['packages'][package] = importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        result['packages'][package] = 'NO INSTALADO'
try:
    import torch
    result['cuda_available'] = torch.cuda.is_available()
    result['cuda_build'] = torch.version.cuda
    result['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
except ImportError:
    result['cuda_available'] = False
model = root / 'models/modelo_v2.pt'
result['model_exists'] = model.exists()
if model.exists():
    manifest = json.loads((root / 'models/manifest.json').read_text(encoding='utf8'))
    expected = manifest['model_sha256']
    result['model_checksum_ok'] = hashlib.sha256(model.read_bytes()).hexdigest() == expected
    policy = root / 'models/politica_demo.json'
    result['policy_checksum_ok'] = policy.exists() and hashlib.sha256(policy.read_bytes()).hexdigest() == manifest['policy_sha256']
localizer = root / 'models/localizador_hoja.pt'
result['localizer_exists'] = localizer.exists()
if localizer.exists():
    lm = json.loads((root / 'models/localizador_hoja_manifest.json').read_text(encoding='utf8'))
    result['localizer_checksum_ok'] = hashlib.sha256(localizer.read_bytes()).hexdigest() == lm['sha256']
else:
    result['localizer_note'] = 'sin localizador entrenado: se usa el geométrico de fondo controlado'
head = root / 'models/clasificador_defectos.pt'
result['defect_classifier_exists'] = head.exists()
if head.exists():
    hm = json.loads((root / 'models/clasificador_defectos_manifest.json').read_text(encoding='utf8'))
    result['defect_classifier_checksum_ok'] = hashlib.sha256(head.read_bytes()).hexdigest() == hm['sha256']
print(json.dumps(result, ensure_ascii=False, indent=2))
