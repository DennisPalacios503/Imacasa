"""Descarga desde GitHub Releases los tres modelos y verifica su SHA-256 antes de instalarlos.

Usa GitHub CLI (gh) si está instalado. Si no, descarga con Python: repositorio público sin credenciales;
repositorio privado con la variable de entorno GITHUB_TOKEN (token con permiso de lectura del repositorio).
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description='GitHub CLI (gh) si existe; si no, descarga directa (GITHUB_TOKEN para repositorios privados).')
parser.add_argument('--repo', required=True, help='propietario/repositorio')
parser.add_argument('--tag', default='model-v0.6.7')
args = parser.parse_args()
if args.repo.startswith('-') or args.repo.count('/') != 1:
    parser.error('Indicar propietario/repositorio')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download_without_gh(repo, tag, name, folder):
    """Descarga un archivo de un release sin GitHub CLI."""
    token = os.environ.get('GITHUB_TOKEN', '').strip()
    target = Path(folder) / name
    try:
        if token:
            request = urllib.request.Request(f'https://api.github.com/repos/{repo}/releases/tags/{tag}',
                                             headers={'Authorization': f'Bearer {token}', 'Accept': 'application/vnd.github+json'})
            with urllib.request.urlopen(request, timeout=60) as response:
                assets = json.load(response)['assets']
            match = [a for a in assets if a['name'] == name]
            if not match:
                raise SystemExit(f'{name}: no está entre los archivos del release {tag}.')
            request = urllib.request.Request(match[0]['url'], headers={'Authorization': f'Bearer {token}',
                                                                      'Accept': 'application/octet-stream'})
        else:
            request = urllib.request.Request(f'https://github.com/{repo}/releases/download/{tag}/{name}')
        with urllib.request.urlopen(request, timeout=600) as response, target.open('wb') as out:
            shutil.copyfileobj(response, out)
    except urllib.error.HTTPError as error:
        hint = ('Si el repositorio es privado, cree un token en GitHub (Settings > Developer settings > Personal access tokens, '
                'permiso de lectura de Contents) y ejecute antes: $env:GITHUB_TOKEN="SU_TOKEN" (PowerShell). '
                if error.code in (401, 403, 404) and not token else '')
        raise SystemExit(f'{name}: error HTTP {error.code} al descargar el release {tag} de {repo}. {hint}'
                         'Compruebe también que la etiqueta existe.') from error
    return target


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
        if shutil.which('gh'):
            subprocess.run(['gh', 'release', 'download', args.tag, '--repo', args.repo,
                            '--pattern', name, '--dir', temporary], check=True)
            candidate = Path(temporary) / name
        else:
            print(f'{name}: descargando sin GitHub CLI...', file=sys.stderr)
            candidate = download_without_gh(args.repo, args.tag, name, temporary)
        if sha(candidate) != digest:
            raise SystemExit(f'{name}: hash incorrecto; descarga rechazada, archivo local sin modificar.')
        models.mkdir(exist_ok=True)
        destination.write_bytes(candidate.read_bytes())
    print(f'{name}: descargado y verificado.')
