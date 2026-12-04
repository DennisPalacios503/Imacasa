# Cambios

## 0.6.7 (documentación) — 2026-12-03
- `README.md` reescrito según la rúbrica: cómo correr, contrato, resultados y fallos, esquema de planta, MLOps (CI/CD, versionado, reentrenamiento, monitoreo), plan a 6 meses, hardware y costos, estimación de datos, tres estaciones y estado honesto. El README técnico anterior pasó a `docs/DETALLE_TECNICO.md`.
- Nuevo `scripts/benchmark_pipeline.py` y `docs/benchmark_gpu_kaggle.ipynb`; evidencia en `evidence/benchmark_pipeline_*.json`: GPU T4 3.0 s y 5.9 s por pieza, CPU 9.0 s y 68.4 s (sin clasificador cargado).
- CI en GitHub Actions ejecutado: 6 ejecuciones en verde. Release `model-v0.6.7` publicado con los tres modelos; `scripts/fetch_model.py` verificado (descarga y SHA-256) y ahora funciona sin GitHub CLI (token `GITHUB_TOKEN` si el repositorio es privado).
- Docker CPU en Windows con v0.6.7: `/health`, `/info` y `/predict` correctos con el clasificador cargado (26.6 s en CPU de escritorio).
- `pyproject.toml`: ruff excluye los notebooks de `docs/`. La versión de la aplicación sigue en 0.6.7.

## 0.6.7 — 2026-12-02: CI sin pesos
- Las pruebas que leen `models/localizador_hoja.pt` y `models/clasificador_defectos.pt` se omiten cuando faltan (los `.pt` están en `.gitignore`); antes el CI de GitHub habría fallado. Simulado con una copia sin pesos.
- `.github/workflows/ci.yml`: `checkout@v6` (última versión confirmada: v6.0.2), `setup-python@v5`, `upload-artifact@v4`. Antes `@v7`, no confirmada. El CI sigue SIN ejecutarse en GitHub: queda pendiente hasta el primer `push`.

## 0.6.6 — 2026-12-02: sin etiquetas ni aviso amarillo
- Interfaz: se quitaron las tres etiquetas superiores (motor, versión del modelo, operación propuesta) y el aviso amarillo "Demostrador, no liberación industrial". La advertencia de que el resultado es experimental sigue en el panel de resultado (`verdicttag` y explicación). Nota: las imágenes `auto_PC08_*.png` de `examples/` tienen un fondo azul compuesto digitalmente (v0.5); no son fotos reales.

## 0.6.5 — 2026-12-02: interfaz sin simulaciones ni paneles de evidencia
- Se conserva el diseño de la v0.6.3 (con la guía de condiciones de captura). Se quitaron: los tres botones **Simulación**, el panel **Evidencia de limitaciones**, el botón **Comprobar encuadre** y el bloque **Trazabilidad técnica** (JSON y descarga). **Inspeccionar automáticamente** ahora está arriba de la imagen.
- Las métricas muestran la puntuación del clasificador y su umbral cuando el veredicto sale del clasificador, y el detector de anomalías como apoyo. Probado en Chrome con las tres fotos de `examples/` (OK, DEFECTO, Repetir captura; sin errores de JavaScript).
- Las rutas `/locate` y los ejemplos derivados siguen en la API, sin botón en la interfaz. README reescrito para la v0.6.
- Nota: la v0.6.4 (interfaz minimalista) se reemplaza por esta; no era el diseño pedido.

## 0.6.3 — 2026-12-02: clasificador de defectos sintéticos entrenado e integrado
- Nuevo: `models/clasificador_defectos.pt` + manifest (entrenado en Kaggle T4; 20 fotos × 6 variantes; sha256 `b5bcddaa…adc9`). `/info` y `/predict` informan `verdict_source: synthetic-classifier`.
- Nuevo: `scripts/make_synthetic_example.py`, `examples/sintetico_DSC00437_defectos.png` (+ `.json` con semilla y hashes), informe `evidence/localizador_v1_sobre_fotos_con_clasificador_*.json`.
- Resultado honesto: sobre las 26 fotos reales aceptadas da OK en 24; falla en DSC00462 (defecto visible) y en DSC00455 (OK aparente). Ver `docs/ESTADO_Y_ALCANCE.md`.

## 0.6.2 — 2026-12-02: ejemplos crudos y entrega al equipo
- Verificado en el PDF: el contrato fija `verdict` en `OK` o `DEFECTO`; **no** se añadió un estado `NO_INSPECCIONABLE`. Una captura no inspeccionable sigue devolviendo 422, y se documenta como caso de fallo (el profesor pide mostrar uno).
- Nuevo: `examples/captura_cruda_DSC00437.jpg`, `..._DSC00485.jpg`, `captura_cruda_rechazada_DSC00500.jpg` + `examples/raw_provenance.json`, `docs/ENTREGA_A_COMPANEROS.md`, README con las pruebas `curl` (55 pruebas).

- Corrección: `scripts/train_defect_head.py` redimensiona las fotos a 1600 px de lado largo (`load_photo`) antes de localizar y codificar; sin eso fallaba con las fotos originales de la cámara (> 4096 px) y habría cambiado la escala de las ventanas.

## 0.6.1 — 2026-12-02: etapa 2 con defectos sintéticos (código listo; sin entrenar)
- `scripts/synthetic_defects.py` (rayón, mancha, golpe, picaduras sobre la hoja localizada, con máscara de defecto), `app/defect_head.py` (regresión logística sobre las ventanas de 1536 dimensiones), `scripts/train_defect_head.py`, `docs/entrenar_defectos_sinteticos_kaggle.ipynb`, `tests/test_stage2.py` (8 pruebas; 54 en total).
- `VisionEngine`: si existe `models/clasificador_defectos.pt` (+ `clasificador_defectos_manifest.json`), el veredicto sale del clasificador (`verdict_source: synthetic-classifier`) y el detector de anomalías se conserva en `anomaly_score`, `anomaly_verdict`. Sin ese archivo, todo sigue como en 0.6.0. `VERDICT_SOURCE=anomaly` fuerza el detector anterior.
- Declaración obligatoria: entrenado con defectos sintéticos; demuestra el mecanismo, no mide desempeño sobre defectos reales de IMACASA. Prueba de humo en CPU con 5 fotos (no es el modelo final; no se entrega).

## 0.6.0 — 2026-12-02: localizador de hoja entrenado (etapa 1)
- `app/localization.py`: `locate_blade_learned` usa `models/localizador_hoja.pt` (segmentador entrenado, carga con `weights_only=True`). Rechaza: sin hoja, varias hojas, baja confianza, área o forma dudosa, pocas ventanas. Si el archivo no existe, se usa el localizador geométrico anterior. `region_source` = `automatic_learned`.
- Modelo de verdad: modelo de defectos (`modelo_v2.pt`), umbral (1.2827057838439941) y referencias **sin cambios**.
- Localizador: 29 fotos de ajuste con máscaras automáticas (Grounding DINO + SAM) revisadas a ojo, 5 de examen; IoU de validación 0,898 contra máscaras automáticas (optimista: época elegida sobre esas 5 fotos). Manifest: `models/localizador_hoja_manifest.json`. Alcance: no mide defectos ni generalización.
- Nuevo: `scripts/evaluate_localizer.py` (informe en `evidence/localizador_v1_sobre_fotos_*.json`), `tests/test_localizer_learned.py`, `docs/autoetiquetar_hoja_kaggle.ipynb`, `--masks/--exclude` en `scripts/train_localizer.py`, comprobación del localizador en `scripts/doctor.py`, `/info` informa el localizador activo.
- `tests/conftest.py`: las pruebas heredadas usan el localizador geométrico; las marcadas `learned` usan el entrenado.

## 0.5.1 — revisión 2026-12-01 (sobre 0.5.0; modelo, umbral y pesos **sin cambios**)
- UI: corrige texto de localización obsoleto, chip `CPU · CPU`, etiqueta fija de región; "Repetir captura" con estilo propio; descarga de JSON de trazabilidad; marca de umbral en la barra; panel plegable de evidencia (PC08_164 y PC08_164 ×0.8, con máscara previa y aclarado en pantalla).
- API: `APP_VERSION` única (0.5.1); lista `EXAMPLES` única; ejemplo derivado `examples/PC08_164_brillo_0_8.png` con procedencia en `examples/derived_provenance.json`.
- Nuevo: `scripts/benchmark_engine.py` (latencia por etapas, CPU/GPU), `scripts/make_derived_examples.py`, `tests/test_v051.py` (6 pruebas).
- `scripts/benchmark.py`: imagen por defecto ahora `examples/auto_PC08_159.png` (recorre localización).
- `compose.yaml`: `TORCH_THREADS` configurable. `.gitignore`: `.env.*`, `*.log`.
- Docs nuevas: `ESTADO_Y_ALCANCE`, `GUIA_GPU_KAGGLE_T4`, `PLAN_DATOS_MODO_B`, `GUION_PRESENTACION`; README y MATRIZ_RUBRICA corregidos.
- Evidencia nueva (la anterior se conserva): `evidence/v050_*_sandbox.json`, `v051_PC08_164_brightness_repro.json`, `interfaz_v051_*.png`.
