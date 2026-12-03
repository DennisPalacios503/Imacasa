# Guía realista para probar GPU (Kaggle T4 o equipo NVIDIA)

Objetivo: **medir** si la GPU reduce la latencia y comprobar que las puntuaciones coinciden con las de referencia. No se asume mejora: se mide. Estado actual: **ninguna prueba GPU ejecutada** en esta revisión.

## Qué se compara y qué no debe cambiar
Mismo checkpoint (`modelo_v2.pt`, SHA-256 `50ec2038…a86c`), mismo umbral 1.2827057838, mismo preprocesamiento. Criterio de coincidencia: diferencia absoluta < 0.01 contra la referencia y **mismo veredicto** (Kaggle T4 y CPU local ya coincidían a ≤ 3.1e-6 en 3 imágenes). Si algo no coincide, se investiga; **no se ajusta el umbral por dispositivo**.

## Ruta A — Kaggle (solo motor, sin HTTP)
Kaggle no permite Docker ni recibir conexiones, así que mide el motor, no la API ni el túnel.
1. Crear un Dataset privado con el ZIP completo de `demo/` (incluye `models/modelo_v2.pt`).
2. Notebook → Accelerator **GPU T4 x2** (no P100: no soporta las versiones recientes de PyTorch). Internet solo si hace falta instalar algo.
3. Celdas (usar el PyTorch que trae Kaggle; no reinstalarlo):
```python
!cp -r /kaggle/input/NOMBRE_DATASET/demo /kaggle/working/demo
%cd /kaggle/working/demo
!python -m scripts.doctor                       # debe decir cuda_available: true y model_checksum_ok: true
!python -m scripts.benchmark_engine --device cuda --repeats 5 --tag kaggle_t4
!python -m scripts.benchmark_engine --device cpu  --repeats 3 --tag kaggle_cpu
!pip install -q fastapi==0.115.12 python-multipart==0.0.20 httpx==0.28.1
!DEVICE=cuda python -m scripts.smoke_real       # contrato real + comparación con Kaggle (tol. 0.01)
```
4. Descargar los `evidence/benchmark_engine_*.json` generados y guardarlos en el repositorio. Cada uno registra GPU, driver, versiones de torch/CUDA, hashes, memoria pico, etapas (decodificación, localización, extracción, distancias) y diferencia contra la referencia.

Lectura esperada (hipótesis, no resultado): en un CPU de 2 núcleos, la extracción de características fue ~98 % del tiempo; si en T4 sigue dominando, la GPU ayuda; si la localización (OpenCV, siempre CPU) o la decodificación pasan a dominar, la ganancia se acota. Solo el JSON dirá cuál.

## Ruta B — Equipo NVIDIA con Docker (API completa)
Requisitos: controlador compatible con CUDA 12.6 (comprobar en la documentación de NVIDIA), Docker con acceso a GPU (WSL2 en Windows; NVIDIA Container Toolkit en Linux). Verificar `nvidia-smi` en el host.
```sh
python scripts/setup_local.py
docker compose -f compose.yaml -f compose.gpu.yaml up --build -d
docker compose logs --tail 50
```
Comprobar con credenciales que `/info` diga `"device": "cuda"` y el nombre de la tarjeta. Luego:
```sh
python scripts/benchmark.py --url http://localhost:8000 --user equipo_pc08 --image examples/auto_PC08_159.png --repeats 5
python scripts/benchmark.py --url http://localhost:8000 --user equipo_pc08 --image examples/auto_PC08_162.png --repeats 5 --output evidence/benchmark_gpu_162.json
```
Repetir con `compose.yaml` solo (CPU) para comparar en el **mismo** equipo. Los archivos de salida distintos evitan sobrescribir.
Riesgo conocido: la ruta CUDA del `Dockerfile` usa `--index-url` del índice de PyTorch; si pip no resuelve alguna dependencia, cambiar ese índice a `--extra-index-url` y registrar el cambio. No se probó aquí.

## Si la GPU no basta: propuestas (no implementadas)
Cualquier cambio numérico altera las puntuaciones y puede mover casos cerca del umbral (PC08_164 está al 1.6 %). Antes de adoptar uno:
| Cambio | Qué cambia | ¿Invalida el umbral? | Evidencia necesaria |
|---|---|---|---|
| Mayor tamaño de lote | Solo el reparto del trabajo (hoy 32) | No, salvo ruido de coma flotante | Puntuaciones en 7 fotos y controles dentro de 0.01 |
| `torch.compile` | Mismo cálculo, kernels distintos | Probablemente no | Igual que arriba + registro de versiones |
| FP16/autocast | Precisión numérica | **Sí, puede** | Reajustar con `fit_model`, nuevo manifiesto/umbral, repetir controles de brillo y revisar PC08_164 |
| Menos ventanas / otro stride | Cobertura y p95 | **Sí** | Es un modelo nuevo: nuevo umbral y nueva versión |
Regla: si el veredicto o la puntuación cambian fuera de tolerancia, es un **modelo candidato** (carpeta nueva, hash nuevo, sin sobrescribir `modelo_v2.pt`), no una optimización.

## Qué reportar
Dispositivo, driver, versiones, mediana/mín/máx por etapa, repeticiones, y la frase "una imagen/pocas imágenes, sin significancia estadística". No reportar "X ms" sin ese contexto ni citar los 35 ms del Checkpoint.
