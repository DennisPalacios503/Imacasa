"""Genera credenciales locales; nunca sobrescribe un .env existente."""
import secrets
from pathlib import Path

root = Path(__file__).resolve().parents[1]
target = root / '.env'
if target.exists():
    print('Ya existe .env; no se modificó. Consultalo para ver las credenciales.')
else:
    target.write_text('API_USER=equipo_pc08\nAPI_PASSWORD=' + secrets.token_urlsafe(24) + '\n', encoding='utf8')
    print('Credenciales creadas en .env. Abrí ese archivo para iniciar sesión; no lo subas al repositorio.')
