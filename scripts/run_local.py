"""Arranque sin Docker después de instalar requirements.txt."""
import os
from pathlib import Path

import uvicorn

root = Path(__file__).resolve().parents[1]
envfile = root / '.env'
if not envfile.exists():
    raise SystemExit('Primero ejecutar python scripts/setup_local.py y consultar las credenciales en .env.')
for line in envfile.read_text(encoding='utf8').splitlines():
    if line.strip() and not line.lstrip().startswith('#'):
        key, value = line.split('=', 1)
        if key.strip() in {'API_USER', 'API_PASSWORD'}:
            os.environ.setdefault(key.strip(), value.strip())
if __name__ == '__main__':
    uvicorn.run('app.main:app', host='127.0.0.1', port=8000, workers=1)
