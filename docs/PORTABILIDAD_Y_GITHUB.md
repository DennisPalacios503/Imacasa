# Un proyecto, dos formas de ejecutar

El modelo y el umbral son los mismos en CPU y GPU. No se promete igual velocidad ni compatibilidad con literalmente cualquier computadora. La base probada es Windows x86-64 / Python 3.12 / CPU. Linux x86-64 con Docker y NVIDIA CUDA se preparan como rutas soportadas por configuración, pendientes de prueba en el equipo de presentación. macOS tiene una ruta nativa CPU propuesta, todavía sin validar; no se entrega aceleración Apple MPS ni AMD.

## CPU: trabajo del equipo

Desde una copia completa, generar `.env` con `python scripts/setup_local.py`, después ejecutar `docker compose up --build -d`. Cada compañero usa sus propias credenciales locales. No necesita T4 ni volver a entrenar. Recomendación práctica inicial: 8 GB de RAM, mejor 16 GB, y varios GB libres para Docker/dependencias; no es un mínimo certificado. Medir el rendimiento en cada equipo.

Sin Docker: entorno Python 3.12, instalar `requirements.txt` y ejecutar `python -m scripts.run_local`. En macOS, usar `requirements-macos.txt` en su lugar y `DEVICE=cpu`; esta ruta no fue probada aquí. La entrega evaluada debe probarse finalmente en Docker.

## NVIDIA: presentación

Requisitos: GPU NVIDIA compatible, controlador compatible con CUDA 12.6 y Docker configurado para acceder a ella. Windows requiere el soporte GPU de Docker Desktop/WSL2; Linux requiere NVIDIA Container Toolkit. Verificar `nvidia-smi` en el host. No instalar componentes sin comprobar compatibilidad con el equipo.

```sh
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d
docker compose logs --tail 50
```

El archivo adicional instala PyTorch CUDA y reserva una GPU. `DEVICE=cuda` hace que el arranque falle claramente si no tiene acceso a GPU; no simula aceleración. Consultar `/info` con credenciales: `runtime.device` debe decir `cuda` y mostrar el nombre de la tarjeta. Para volver a CPU, ejecutar el comando del apartado anterior.

Instalación nativa alternativa: `pip install -r requirements-gpu.txt -r requirements-dev-tools.txt`, `DEVICE=cuda` y `python -m scripts.run_local`. En PowerShell, establecer el dispositivo con `$env:DEVICE="cuda"`. El archivo `requirements-dev-tools.txt` agrega las herramientas de prueba sin reinstalar PyTorch CPU. Reservar `requirements-dev.txt` para la instalación CPU. La ruta Docker es preferente para la evaluación. La imagen CPU no empieza a usar GPU solo porque el equipo la tenga.

El cambio de hardware puede producir pequeñas diferencias de coma flotante. `python -m scripts.smoke_real` comprueba puntuaciones contra Kaggle con tolerancia 0.01; debe ejecutarse en el entorno elegido. No ajustar el umbral por computadora.

## GitHub y colaboración

1. Crear un repositorio privado con nombre acordado por el equipo. No se ha creado ni publicado uno automáticamente.
2. Subir el contenido del ZIP de código (la carpeta raíz contiene `app`, `.github`, `Dockerfile`, etc.). Conservar archivos ocultos como `.github` y `.gitignore`.
3. Mantener `.env`, logs y entornos locales fuera de Git. Nunca incluir credenciales del túnel en el repositorio; van en la entrega privada del profesor.
4. Publicar el archivo `models/modelo_v2.pt` como asset de un release `model-v0.2` en ese mismo repositorio privado. Evita introducir el binario de unos 100 MB en el historial de Git. El manifiesto pequeño sí va en Git.
5. Los compañeros clonan el repositorio y, con GitHub CLI autenticado, ejecutan `python scripts/fetch_model.py --repo PROPIETARIO/REPOSITORIO`. La descarga solo se instala si su SHA-256 coincide. También pueden copiar el archivo desde el ZIP completo y ejecutar `python scripts/doctor.py`.
6. Cada cambio se trabaja en una rama y entra por pull request. Revisar la CI antes de fusionar. Etiquetar una versión estable para la presentación.
7. Añadir colaboradores desde GitHub con acceso al repositorio. Este paquete no envía invitaciones ni concede permisos.

Propuesta de reparto sin asignar personas: un responsable de API/Docker, uno de pruebas/datos, uno de UI/presentación y uno de informe/MLOps. Acordar quién integra; no modificar simultáneamente pesos o umbral sin registrar la decisión.

## Ensayo obligatorio antes de presentar

- Comprobar Docker y `/info`; registrar el dispositivo real.
- Ejecutar `scripts/smoke_real.py` y conservar su evidencia. Esa prueba usa el motor local del entorno, no el servicio remoto.
- Medir el servicio elegido: `python scripts/benchmark.py --url http://localhost:8000 --user equipo_pc08 --image examples/PC08_162.png --repeats 5`. Solicita contraseña sin guardarla; hace una pasada de calentamiento y cinco medidas. Repetir para los otros dos ejemplos.
- Probar desde otra computadora los cuatro comandos del profesor, con URL y credenciales vigentes. Grabar una copia de respaldo, sin sustituir la prueba en vivo.
- Mostrar al menos un resultado OK, uno DEFECTO y la falla PC08_164, aclarando que DEFECTO predicho no constituye defecto real confirmado.
- Completar portada y revisar el máximo de 25 páginas del informe. No entregar URLs o credenciales de ejemplo.

Fuentes: https://docs.docker.com/compose/how-tos/gpu-support/ ; https://docs.docker.com/desktop/features/gpu/ ; https://pytorch.org/get-started/previous-versions/ ; https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html
