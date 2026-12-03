@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === PC08: iniciar servicio ===
docker --version >nul 2>&1
if errorlevel 1 (
  echo ERROR: Docker no esta instalado o no esta en el PATH. Instala Docker Desktop y abrelo.
  pause & exit /b 1
)
docker info >nul 2>&1
if errorlevel 1 (
  echo ERROR: Docker Desktop esta cerrado. Abrelo, espera a que diga "running" y vuelve a ejecutar este archivo.
  pause & exit /b 1
)
if not exist models\modelo_v2.pt (echo ERROR: faltan los modelos en la carpeta models. Ver docs\GUIA_PASO_A_PASO_EQUIPO.md & pause & exit /b 1)
if not exist models\localizador_hoja.pt (echo ERROR: falta models\localizador_hoja.pt & pause & exit /b 1)
if not exist models\clasificador_defectos.pt (echo ERROR: falta models\clasificador_defectos.pt & pause & exit /b 1)
if not exist .env (
  set "PWD_NUEVA=pc08-%RANDOM%%RANDOM%%RANDOM%"
  setlocal enabledelayedexpansion
  > .env echo API_USER=equipo_pc08
  >> .env echo API_PASSWORD=!PWD_NUEVA!
  echo Se creo .env con usuario equipo_pc08 y clave !PWD_NUEVA!
  echo Guardala: es la que se entrega al profesor en la portada del informe.
  endlocal
)
docker compose down >nul 2>&1
docker compose up --build -d
if errorlevel 1 (echo ERROR al construir. Copia el mensaje de arriba. & pause & exit /b 1)
echo.
echo Esperando a que el servicio responda...
for /l %%i in (1,1,40) do (
  curl.exe -s -o nul -w "%%{http_code}" http://localhost:8000/health | find "200" >nul && goto listo
  timeout /t 3 >nul
)
echo El servicio no respondio en 2 minutos. Revisa: docker compose logs --tail 50
pause & exit /b 1
:listo
echo Listo: http://localhost:8000  (usuario y clave en el archivo .env)
start http://localhost:8000
pause
