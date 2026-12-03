> **Nota 2026-12-02:** documento anterior a v0.6.7. El estado vigente y la comparación con la rúbrica están en `docs/RELEVO_ESTADO_VS_RUBRICA.md`.

# Estado y alcance de PC08 — v0.6.0 (revisión del 2026-12-02)

Fuente de verdad para el informe y la presentación. Cada fila dice **quién lo comprobó y dónde**. Lo marcado "reportado por el equipo" no fue reejecutado en esta revisión.

Entorno de la revisión: Linux x86-64, Python 3.13, 2 vCPU, **sin GPU y sin demonio Docker**, PyTorch 2.7.0 (misma versión que el Dockerfile). Los tiempos de ese entorno (5–40 s por inferencia) no representan su equipo.

## Implementado (existe en el código)
- API FastAPI: `/health` (pública), `/info`, `/locate`, `/predict` (HTTP Basic), una inferencia a la vez (429 si hay otra).
- Interfaz de estación automática: cargar → comprobar encuadre (opcional) → inspeccionar → `OK` / `DEFECTO` experimental / `Repetir captura`; descarga del JSON de trazabilidad; panel plegable de evidencia de limitaciones.
- Modelo no paramétrico tipo PatchCore (WideResNet50-2 congelada, ventanas 48/24, 2 referencias, p95 > 1.2827057838 ⇒ DEFECTO).
- Localización geométrica Lab con rechazo `CAPTURE_NOT_INSPECTABLE` (422).
- Hashes de modelo/política verificados al arrancar, logs JSONL rotativos, Dockerfile, `compose.yaml` (CPU), `compose.gpu.yaml`, workflow de CI, scripts de ajuste/evaluación/benchmark, documentación de reentrenamiento, revisión humana, fuga de datos y rollback.

## Validado (ejecutado, con evidencia)
| Qué | Resultado | Dónde |
|---|---|---|
| `ruff check .` | sin errores | revisión 2026-12-01 |
| `pytest -q` | **46 passed** (34 de v0.4 + 6 de v0.5.1 + 3 + 3 de la etapa 1) | revisión 2026-12-02 |
| Inferencia real reproduce Kaggle | 159 → 1.065196 OK; 162 → 1.337050 DEFECTO; 164 → 1.262689 OK (diferencia ≤ 3.1e-6 con Kaggle T4) | `evidence/v050_local_real_smoke_sandbox.json` |
| Pipeline automático v0.5 | 159 y 162 aceptadas; 164 rechazada por forma; las 7 fotos originales rechazadas (422) | `evidence/v050_automatic_capture_results_sandbox.json` |
| Servidor real (uvicorn) + curl | `/health` 200, `/info` sin auth 401, con auth 200, `/predict` 200, rechazo 422, `/docs` 404 | revisión 2026-12-01 |
| UI en Chromium headless (v0.5.1) | flujo aceptado, rechazado y evidencias; sin errores de consola | `evidence/interfaz_v051_*.png` |
| Inestabilidad de PC08_164 reproducible | 1.262689 OK → 1.337016 DEFECTO con brillo ×0.8 (documentado: 1.337015) | `evidence/v051_PC08_164_brightness_repro.json` |
| Merge `compose.yaml` + `compose.gpu.yaml` | válido (`docker compose config`, sin construir) | revisión 2026-12-01 |
| Docker Compose CPU (v0.4) | arrancó en la máquina del equipo el 2026-11-30 | **reportado por el equipo** |

## Parcialmente implementado
- **Localización automática:** funciona en composiciones digitales y rechaza las 7 fotos originales. No hay ninguna captura real de estación; no valida segmentación industrial.
- **MLOps:** hashes, logs, CI escrito, políticas documentadas. CI nunca ejecutada en GitHub; sin DVC/MLflow/registro central.
- **GPU:** configuración preparada y su merge es válido; ni la imagen CUDA ni la inferencia en GPU se han ejecutado. Guía en `docs/GUIA_GPU_KAGGLE_T4.md`.
- **Monitoreo:** resumen descriptivo de logs de pruebas locales, no de producción.

## Pendiente
Publicar en GitHub y ejecutar CI real · túnel ngrok/Cloudflare probado desde otra máquina · benchmark en T4/NVIDIA · reconstruir y probar Docker con v0.5.1 · DVC/MLflow o registro de modelos (si se decide) · datos confirmados por QA · conjunto de prueba independiente · métrica industrial · informe PDF (≤25 págs.), presupuesto, esquema de planta.

## No viable con los datos actuales
- Reportar accuracy, AUROC, precisión, recall o sensibilidad: no hay etiquetas confiables ni prueba independiente.
- Entrenar clasificador supervisado o YOLO: no hay defectos confirmados.
- **Modo B** (cajas por región defectuosa): exige defectos confirmados con anotación por región; la silueta azul no cuenta.
- Calibrar o justificar el umbral: salió de controles cruzados sobre 2 referencias y se fijó tras observar resultados.
- Afirmar validez de la segmentación en planta, tolerancias, torsión o ciclo de 1–2 s.

## Hallazgos de esta revisión
| # | Hallazgo | Estado |
|---|---|---|
| 1 | En el flujo automático, PC08_164 se **rechaza por forma** y nunca llega al modelo: la falla que debe conservarse no era demostrable desde la interfaz | Corregido: panel de evidencia con PC08_164 y PC08_164 ×0.8 (máscara previa, aclarado en pantalla) |
| 2 | Texto de localización obsoleto tras un rechazo; chip `CPU · CPU`; región siempre "Automática"; "Repetir captura" con el mismo color que DEFECTO | Corregido |
| 3 | README con instrucciones de v0.4 (clics manuales, "Localizar sin inspeccionar", mapa de distancias) | Corregido |
| 4 | Margen de PC08_164 al umbral: 1.6 %. El aviso "cerca del umbral" solo salta bajo 5 %, y aun así la inestabilidad existe | Documentado; no se tocó el umbral |
| 5 | Dependencia de escala: ventanas de 48 px sobre fotos de 1600×1200. Otra cámara/distancia cambia las puntuaciones | Documentado en README |
| 6 | Versiones `@v7` de checkout/setup-python/upload-artifact en el CI: no pude confirmarlas (hay indicios de que existen para las dos primeras) | **Abierto**: si falla el primer CI, bajar a la última versión que muestre GitHub |
| 7 | `Dockerfile` instala CUDA con `--index-url` (sustituye PyPI). Si falla al resolver dependencias, usar `--extra-index-url` | **Abierto** (no probable aquí: proxy bloquea el índice de PyTorch) |
| 8 | `data/pc08` y `examples/` contienen imágenes de IMACASA. Publicar solo en repositorio **privado** o con autorización | **Abierto**: decisión del equipo |
| 9 | `TORCH_THREADS` fijo en 4 aunque el equipo tenga menos núcleos | Corregido: configurable desde `.env` |
| 10 | Límite real de 16 MP totales (4096×4096 se rechaza) no estaba documentado | Corregido en README |
| 11 | El modelo se exportó con torch 2.11 y la imagen usa 2.7.0; carga y puntúa igual (≤3.1e-6) | Verificado |
| 12 | De las 200 fotos solo ~25 muestran una hoja utilizable (001–136 son operarios/apilamientos; el resto, hojas sobre granito). El localizador por color rechaza las 200 (fondo no uniforme) | Etapa 1 en curso: kit de etiquetado y `scripts/train_localizer.py` (probado solo con humo en CPU; **sin modelo entrenado aún**) |
| 13 | Un localizador por textura (hoja lisa vs granito) se probó y **falló**: no sirve | Descartado; no integrado |

## Antes de publicar en GitHub
1. Repositorio **privado**; `.env`, `logs/`, `models/*.pt` fuera (ya en `.gitignore`).
2. Subir `modelo_v2.pt` como Release `model-v0.2`; verificar con `scripts/fetch_model.py` y su SHA-256.
3. Etiquetar el estado previo como `v0.5.0` y este como `v0.5.1`.
4. Revisar la primera ejecución de CI; ajustar versiones de Actions si hace falta.
5. No escribir en el repositorio ninguna afirmación de la sección "No viable".


## Etapa 1 — localizador de hoja entrenado (v0.6.0, 2026-12-02)
**Qué es.** Un segmentador binario (cuerpo WideResNet50-2 + cabeza ligera) que reemplaza al localizador por color cuando existe `models/localizador_hoja.pt`. Rechaza con 422 `CAPTURE_NOT_INSPECTABLE` si no hay hoja, hay varias, baja confianza, forma o tamaño dudosos, o pocas ventanas.

**Cómo se entrenó.** 29 fotos de una sola sesión del equipo, con máscaras generadas automáticamente (Grounding DINO + SAM, Kaggle T4), revisadas a ojo y filtradas con la auditoría (46 fotos con pieza visible; 34 con máscara única). 5 fotos de examen. No se usaron etiquetas de defectos.

**Qué se midió.** IoU 0,898 en las 5 fotos de examen contra máscaras automáticas. Es optimista: la mejor época se eligió mirando esas mismas 5 fotos, y las máscaras no son verdad de campo. No mide generalización a otras escenas ni a fotos de IMACASA distintas.

**Comportamiento sobre las 200 fotos** (`evidence/localizador_v1_sobre_fotos_*.json`, criterio de aspecto ≥ 2,0): acepta 26 y rechaza 174. De las 154 fotos que la auditoría descartó por mostrar solo la secuencia del puesto, acepta 1 (DSC00440, falso positivo). De las 29 fotos de ajuste acepta 18; las 5 de examen se aceptan. Rechaza hojas pequeñas sostenidas en la mano, hojas cortadas por el encuadre y escenas con varias hojas. Un intento con aspecto ≥ 1,5 aceptó 58 (30 de las descartadas) y se revirtió; su informe se conserva (`..._aspecto1_5_...json`).

**Qué NO significa.** El veredicto `OK`/`DEFECTO` sigue siendo el del detector de anomalías contra 2 referencias; no es un defecto físico confirmado ni una medición de calidad. En fotos de escenas distintas a las de referencia, `DEFECTO` indica sobre todo diferencia visual. Latencia en CPU de 2 vCPU: de 2,5 s a 54 s según el tamaño de la hoja (ventanas); en T4 pendiente de medir.

## Etapa 2 — clasificador con defectos sintéticos (v0.6.3; entrenado en Kaggle T4, 2026-12-02)
**Qué es.** Regresión logística sobre las mismas ventanas y características de 1536 dimensiones del detector actual. Se entrenó con defectos dibujados sobre hojas localizadas (rayón, mancha, golpe, picaduras; clases ilustrativas del equipo, no la taxonomía de IMACASA). Veredicto de la pieza completa (modo A), sin cajas: un `bbox` alrededor de la pieza no cumple el modo B.

**Datos de entrenamiento.** 20 fotos con hoja detectada (a 1600 px de lado largo) × 6 variantes con 1 a 3 defectos sintéticos; 5 fotos de validación. Archivos: `models/clasificador_defectos.pt` y `models/clasificador_defectos_manifest.json` (sha256 `b5bcddaa…adc9`).

**Declaración obligatoria.** Entrenado con defectos sintéticos; demuestra el mecanismo, no mide desempeño sobre defectos reales de IMACASA. Las piezas "limpias" no están confirmadas como OK.

**Métricas (SOBRE DEFECTOS SINTÉTICOS, fotos de la misma sesión).** AUROC por ventana 0,959 y exactitud balanceada por pieza 0,95 en 5 piezas limpias y 30 con defecto dibujado. El umbral (0,9995) se eligió con esas mismas fotos: cifra optimista.

**Comportamiento sobre fotos reales** (`evidence/localizador_v1_sobre_fotos_con_clasificador_*.json`). Sobre las 26 fotos que acepta el localizador, el clasificador da `OK` en 24 y `DEFECTO` en 2 (DSC00440, un fotograma del afilado que el localizador dejó pasar, y DSC00455). Sus puntuaciones están saturadas (0,49 a 1,0) y casi todas quedan bajo el umbral. Contra las tres fotos con clase preliminar de la auditoría: DSC00438 (`OK aparente`) → OK; DSC00455 (`OK aparente`) → **DEFECTO** (falla); DSC00462 (`defecto visible`) → **OK** (falla). El detector de anomalías anterior coincidió con las tres, pero son tres fotos y no demuestran nada.

**Caso reproducible con defectos sintéticos** (`examples/sintetico_DSC00437_defectos.png`, semilla 1, primer intento, sin buscar): la foto original da `OK` (puntuación 0,98175) y la misma con defectos dibujados da `DEFECTO` (1,0). El detector de anomalías da `OK` en ambas (1,007 y 1,103; umbral 1,283). Muestra que el clasificador reconoce lo que se le enseñó; no que reconozca defectos reales.

**Casos donde el demo falla (para el informe).** (1) Defectos reales: el clasificador casi no marca `DEFECTO` en fotos reales y falló en la única foto con defecto visible (DSC00462). (2) Falso positivo en DSC00455. (3) Escenas del afilado: 153 de 154 se rechazan, pero DSC00440 pasa. (4) Pocas fotos, una sola sesión, iluminación no controlada, defectos sintéticos de aspecto artificial.

**Efecto sobre el veredicto.** Con el clasificador presente, `verdict` sale de él y el detector de anomalías queda en `anomaly_score`/`anomaly_verdict`. `VERDICT_SOURCE=anomaly` devuelve el comportamiento anterior. La evidencia de PC08_164 (cambia a DEFECTO con brillo ×0,8) pertenece al detector de anomalías.
