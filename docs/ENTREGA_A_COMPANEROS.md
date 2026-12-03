# Entrega al equipo PC08 — qué hay, qué falta y quién lo hace

Estación PC08, modo **a** (veredicto de la pieza completa, sin cajas). Versión 0.6.7.

## Léanlo en este orden
1. `docs/ESTADO_Y_ALCANCE.md`: qué está implementado, validado, parcial, pendiente y qué NO se puede afirmar.
2. `docs/PLAN_PUNTOS_RUBRICA.md`: cada punto de la rúbrica del profesor, su estado y el siguiente paso.
3. `README.md`: cómo correr, probar con `curl` y desplegar.
4. `docs/GUION_PRESENTACION.md`: guion para exponer.

## Qué es el sistema (para explicarlo en el informe)
Pipeline: foto → **etapa 1** (segmentador entrenado que encuentra la hoja; rechaza lo que no es inspeccionable) → ventanas de 48×48 → características WideResNet50-2 congeladas → **etapa 2** (clasificador entrenado con defectos *sintéticos*) → veredicto `OK`/`DEFECTO` + `confidence`. El detector de anomalías contra 2 referencias se conserva como evidencia (`anomaly_score`, `anomaly_verdict`).

## Reparto sugerido (puntos de la rúbrica)
| Quién | Tarea | Puntos |
|---|---|---|
| Compañero 1 | Docker en su máquina, túnel público (ngrok/Cloudflare) y las 4 pruebas `curl` desde otra red | API en Docker (20) |
| Compañero 2 | Repositorio privado en GitHub, CI real, versionado de datos y modelos, plan de reentrenamiento | MLOps (20) |
| Compañero 3 | Plan de 6 meses, esquema de planta, 3 estaciones, tabla de estimación de datos | 15 + 10 + 10 + 5 |
| Todos | Revisar el informe (≤ 25 páginas, portada con URL del repo, túnel y credenciales) y ensayar la presentación | informe (5) |

## Lo que NO se puede afirmar (les puede costar nota)
- No hay exactitud, AUROC, precisión, recall ni sensibilidad industrial.
- Un `DEFECTO` no es un defecto físico confirmado; el contorno azul no es una caja de defecto.
- El clasificador se entrenó con defectos **sintéticos**: demuestra el mecanismo, no mide desempeño sobre defectos reales de IMACASA. Las clases son ilustrativas del equipo, no la taxonomía de IMACASA.
- El localizador se ajustó a pocas fotos de una sola sesión con máscaras automáticas revisadas a ojo; su IoU 0,898 es optimista y no mide generalización.
- No se ejecutó DVC, MLflow, túnel público, GitHub Actions remoto ni benchmark en GPU. Díganlo como pendiente hasta que lo ejecuten.
- Un recuadro alrededor de toda la pieza NO cumple el modo b.

## Pruebas para la presentación
El contrato exige `verdict` = `OK` o `DEFECTO`, por eso una captura no inspeccionable devuelve **422** y no un veredicto. Es una decisión honesta y se muestra como "caso donde el demo falla" (el profesor lo pide).
```
curl -i -u USUARIO -F "file=@examples/captura_cruda_DSC00437.jpg" https://TU-TUNEL/predict   # 200 + veredicto
curl -i -u USUARIO -F "file=@examples/captura_cruda_DSC00485.jpg" https://TU-TUNEL/predict   # 200 + veredicto
curl -i -u USUARIO -F "file=@examples/sintetico_DSC00437_defectos.png" https://TU-TUNEL/predict   # 200 + DEFECTO (defectos sintéticos inyectados)
curl -i -u USUARIO -F "file=@examples/captura_cruda_rechazada_DSC00500.jpg" https://TU-TUNEL/predict   # 422, caso de fallo
```
En una CPU de 2 núcleos la respuesta tardó entre 2,5 y 54 s según el tamaño de la hoja: midan el tiempo en su máquina antes de presentar y avisen al profesor si hace falta un tiempo límite mayor.

## Escala de las fotos (importante)
Las ventanas del modelo miden 48×48 px y las referencias se calibraron con fotos de **1600×1200**. La API rechaza imágenes de más de 4096 px por lado, y las fotos originales de la cámara superan ese tamaño. Para probar o entrenar, usen fotos reducidas a 1600 px de lado largo (el script de entrenamiento ya lo hace). Cambiar la escala cambia las puntuaciones.

## Casos para el informe (la honestidad cuenta en la nota)
- **OK:** `captura_cruda_DSC00437.jpg`. **DEFECTO:** `sintetico_DSC00437_defectos.png`, que es la misma foto con defectos dibujados; digan siempre que son sintéticos.
- **Fallos reales:** el clasificador marca `OK` en la única foto con defecto visible de la auditoría (DSC00462) y `DEFECTO` en DSC00455 (`OK aparente`). Detalle en `docs/ESTADO_Y_ALCANCE.md`.

## Subir a GitHub (repositorio PRIVADO)
1. En github.com: **New repository**, privado, sin README ni .gitignore.
2. Descomprimir `PC08_*_codigo_GitHub.zip`; entrar a la carpeta `demo`.
3. `git init -b main`, `git add .`, y revisar `git status`: no deben aparecer `.env` ni archivos `.pt`.
4. `git commit -m "PC08"`, `git remote add origin URL`, `git push -u origin main`.
5. Pestaña **Actions**: debe correr el CI (Ubuntu y Windows + construcción de Docker). Anoten el resultado real.
6. **Settings → Collaborators**: invitar al equipo y al profesor.

**Los pesos NO van en el repositorio** (`*.pt` está en `.gitignore`; cada uno pesa casi 100 MB, cerca del límite de GitHub). Quien clone el repositorio necesita los `.pt` aparte para correr Docker: súbanlos como *Release* del repositorio o con Git LFS, y escriban en el README y en la portada del informe dónde descargarlos. Eso es parte de MLOps (compañero 2).

## Pendiente conocido
- Latencia en GPU T4 sin medir (`scripts/benchmark_engine.py`).
- Imagen Docker con GPU (`compose.gpu.yaml`) sin probar.
- Versiones de las acciones de GitHub en `.github/workflows` sin verificar.
- Las fotos de IMACASA van en repositorio **privado**; no subir `.env`.
