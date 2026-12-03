@echo off
chcp 65001 >nul
cd /d "%~dp0"
for /f "tokens=1,* delims==" %%a in (.env) do (
  if "%%a"=="API_USER" set "U=%%b"
  if "%%a"=="API_PASSWORD" set "P=%%b"
)
set "BASE=%~1"
if "%BASE%"=="" set "BASE=http://localhost:8000"
echo Probando %BASE%   (puede tardar: la inferencia corre en CPU)
echo.
echo --- /health (espera 200)
curl.exe -i -s "%BASE%/health"
echo.
echo --- /info sin credenciales (espera 401)
curl.exe -i -s "%BASE%/info" | findstr /b "HTTP"
echo --- /info con credenciales (espera 200)
curl.exe -i -s -u "%U%:%P%" "%BASE%/info" | findstr /b "HTTP"
echo.
echo --- /predict OK esperado (200)
curl.exe -s -w "\nHTTP %%{http_code}  tiempo %%{time_total}s\n" -u "%U%:%P%" -F "file=@examples/captura_cruda_DSC00437.jpg" "%BASE%/predict"
echo.
echo --- /predict con defectos sinteticos (200, DEFECTO)
curl.exe -s -w "\nHTTP %%{http_code}  tiempo %%{time_total}s\n" -u "%U%:%P%" -F "file=@examples/sintetico_DSC00437_defectos.png" "%BASE%/predict"
echo.
echo --- /predict captura rechazada (espera 422)
curl.exe -s -w "\nHTTP %%{http_code}  tiempo %%{time_total}s\n" -u "%U%:%P%" -F "file=@examples/captura_cruda_rechazada_DSC00500.jpg" "%BASE%/predict"
echo.
echo Para probar el tunel: PROBAR.bat https://TU-URL
pause
