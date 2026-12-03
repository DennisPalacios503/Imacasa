"""Descarga desde GitHub Releases los tres modelos y verifica su SHA-256 antes de instalarlos."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description='Requiere GitHub CLI (gh) y acceso al repositorio.')
parser.add_argument('--repo', required=True, help='propietario/repositorio')
parser.add_argument('--tag', default='model-v0.6.7')
args = parser.parse_args()
if args.repo.startswith('-') or args.repo.count('/') != 1:
    parser.error('Indicar propietario/repositorio')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


models = root / 'models'
expected = {
    'modelo_v2.pt': json.loads((models / 'manifest.json').read_text(encoding='utf8'))['model_sha256'],
    'localizador_hoja.pt': json.loads((models / 'localizador_hoja_manifest.json').read_text(encoding='utf8'))['sha256'],
    'clasificador_defectos.pt': json.loads((models / 'clasificador_defectos_manifest.json').read_text(encoding='utf8'))['sha256'],
}
for name, digest in expected.items():
    destination = models / name
    if destination.exists() and sha(destination) == digest:
        print(f'{name}: ya presente y verificado.')
        continue
    with tempfile.TemporaryDirectory() as temporary:
        subprocess.run(['gh', 'release', 'download', args.tag, '--repo', args.repo,
                        '--pattern', name, '--dir', temporary], check=True)
        candidate = Path(temporary) / name
        if sha(candidate) != digest:
            raise SystemExit(f'{name}: hash incorrecto; descarga rechazada, archivo local sin modificar.')
        models.mkdir(exist_ok=True)
        destination.write_bytes(candidate.read_bytes())
    print(f'{name}: descargado y verificado.')
