# PC08 · Inspección visual de machetes asistida por IA — IMACASA

Demostrador y propuesta de implementación de la estación **PC08 (enderezado)** para IMACASA. Versión de la aplicación: **0.6.7** (`CHANGELOG.md`). Alcance declarado: **modo (a), Pass/Fail** — un veredicto `OK` o `DEFECTO` por pieza, sin cajas.

> **Qué es y qué no es.** Es un prototipo funcional de extremo a extremo (foto → veredicto → registro) con modelos entrenados con pocas fotos de una sola sesión y defectos **dibujados por el equipo**. Demuestra el mecanismo; **no mide la precisión sobre defectos reales de IMACASA**, porque todavía no existen defectos reales confirmados por QA. Cada afirmación y su evidencia están en `docs/ESTADO_Y_ALCANCE.md`.

## Acceso para la evaluación

Repositorio privado, con acceso solo para el equipo y el profesor. Las credenciales son únicamente para esta demostración.

| Dato | Valor |
|---|---|
| URL de la API | https://queenie-friskier-unpredictively.ngrok-free.dev |
| Usuario | `equipo_pc08` |
| Contraseña | `pc08-2633587603598` |

Cuatro pruebas (PowerShell, `curl.exe`, con `URL` y `USUARIO` reemplazados): `curl.exe -i URL/health` → 200; `curl.exe -i URL/info` → 401; `curl.exe -i -u USUARIO URL/info` → 200; `curl.exe -i -u USUARIO -F "file=@examples/captura_cruda_DSC00437.jpg" URL/predict` → 200 con veredicto (sección 1 trae los comandos completos). Si ngrok devuelve una página HTML de aviso, añadir `-H "ngrok-skip-browser-warning: 1"`.

---

## Limitaciones conocidas

Resumen en un solo lugar de lo que este prototipo **no** demuestra. El detalle y la evidencia están en las secciones indicadas.

1. **Datos escasos y de una sola sesión.** De unas 200 fotos originales solo unas 25 muestran una hoja utilizable, sin luz controlada; el resto son fotogramas de escena. Los modelos se entrenaron con ellas (sección 3).
2. **Sin defectos reales confirmados.** El clasificador se entrenó con defectos sintéticos dibujados por el equipo. Sus métricas (AUROC por ventana 0.959, exactitud balanceada 0.95) son sobre esos defectos sintéticos y de la misma sesión: **no son una medida de desempeño industrial** (sección 3).
3. **Casos donde falla, documentados.** El clasificador da `OK` en la única foto real con defecto visible (DSC00462); el detector de apoyo cambia PC08_164 de `OK` a `DEFECTO` al reducir el brillo (×0.8); DSC00440 pasa el localizador siendo un fotograma de afilado (sección 3).
4. **Localizador poco generalizado.** Se ajustó con 29 fotos de una sola sesión y se midió con 5 (IoU 0.898, optimista); su generalización a otros turnos, lotes o luz no está medida.
5. **Latencia medida solo en parte.** Los 3.0 s y 5.9 s son de una GPU T4 con el detector de apoyo; el clasificador no se midió. En CPU, un Docker de escritorio tardó unos 12–27 s con la foto estándar y más de 3 minutos con la grande (sección 3).
6. **Todo veredicto requiere revisión humana.** El umbral viene de referencias sin validación industrial y la confianza que devuelve la API es un índice de separación no calibrado (`confidence_kind`, `industrial_validation: false`).
7. **Propuesto, no implementado.** Despliegue sin interrupción (CD), DVC, MLflow, base de datos y tablero de calidad; PC10 y PC12 son solo diseño (secciones 5 y 9).
8. **Costos y retorno son supuestos del equipo.** Horas, tarifas y el costo de USD 50 por reclamo no vienen de IMACASA; se reemplazan con sus datos en el mes 1 (sección 7).

---

## Contenido

1. [Cómo correrlo](#1-cómo-correrlo)
2. [Qué hace el servicio (API y pipeline)](#2-qué-hace-el-servicio)
3. [Resultados reales y casos donde falla](#3-resultados-y-casos-de-fallo)
4. [Esquema de implementación en planta](#4-esquema-de-implementación-en-planta)
5. [MLOps: CI/CD, versionado, reentrenamiento y monitoreo](#5-mlops)
6. [Plan de implementación a 6 meses](#6-plan-a-6-meses)
7. [Hardware, software y costos](#7-hardware-software-y-costos)
8. [Estimación de datos](#8-estimación-de-datos)
9. [Tres estaciones: PC08, PC10 y PC12](#9-tres-estaciones)
10. [Qué está hecho y qué falta](#10-estado-del-proyecto)
11. [Interfaz](#11-interfaz)
12. [Estructura del repositorio y fuentes](#12-estructura-y-fuentes)

Acceso: [Acceso para la evaluación](#acceso-para-la-evaluación) · Limitaciones resumidas: [Limitaciones conocidas](#limitaciones-conocidas).

---

## 1. Cómo correrlo

Requisitos: Docker Desktop y Python 3.12 (para generar credenciales). Los pesos de los modelos **no** están en Git por su tamaño (≈100 MB cada uno): se descargan de un *Release* de GitHub o vienen en el paquete completo.

```sh
# 1) Credenciales (crea .env con una contraseña aleatoria)
python scripts/setup_local.py            # en Windows: INICIAR.bat lo hace por ti

# 2) Pesos: tres archivos en models/ (modelo_v2.pt, localizador_hoja.pt, clasificador_defectos.pt)
python scripts/fetch_model.py --repo DennisPalacios503/Imacasa   # verifica SHA-256 contra los manifiestos

# 3) Servicio
docker compose up --build -d             # CPU. Para NVIDIA: docker compose -f compose.yaml -f compose.gpu.yaml up --build -d
```

El repositorio es privado: la descarga necesita acceso. Con GitHub CLI (`gh auth login`) funciona directamente; sin él, definir antes un token de lectura (`$env:GITHUB_TOKEN="..."` en PowerShell; token clásico con permiso `repo`, o *fine-grained* con *Contents: read* si es el dueño). Cada archivo se acepta solo si su SHA-256 coincide con `models/*manifest.json`.

Abrir **http://localhost:8000** e ingresar con `API_USER` y `API_PASSWORD` de `.env`. En Windows también existen `INICIAR.bat`, `PROBAR.bat` y `DETENER.bat`.

Pruebas rápidas desde la interfaz o con `curl`:

| Archivo de `examples/` | Resultado esperado |
|---|---|
| `captura_cruda_DSC00437.jpg` | `OK` |
| `sintetico_DSC00437_defectos.png` | `DEFECTO` (los defectos están dibujados) |
| `captura_cruda_rechazada_DSC00500.jpg` | HTTP 422 `CAPTURE_NOT_INSPECTABLE` → «Repetir captura» |

Prueba pública (túnel): con el contenedor en marcha, `ngrok http 8000` y las cuatro llamadas siguientes (en PowerShell, `curl.exe`):

```sh
curl -i https://TU-TUNEL/health                       # 200 {"status":"ok"}
curl -i https://TU-TUNEL/info                         # 401 sin credenciales
curl -i -u USUARIO https://TU-TUNEL/info              # 200
curl -i -u USUARIO -F "file=@examples/captura_cruda_DSC00437.jpg" https://TU-TUNEL/predict   # 200, OK
```

La URL del túnel vigente y las credenciales de demostración están en la sección «Acceso para la evaluación» de este README.

Desarrollo y pruebas (Python 3.12): `pip install -r requirements-dev.txt`, `ruff check .`, `pytest -q`. Sin los `.pt`, las pruebas que los necesitan se omiten.

## 2. Qué hace el servicio

**Contrato (`/health`, `/info`, `/predict`).**

| Endpoint | Autenticación | Respuesta |
|---|---|---|
| `GET /health` | no | 200 `{"status":"ok"}` |
| `GET /info` | HTTP Basic | equipo, estación, versión, modo, modelo, timestamp, hashes y límites |
| `POST /predict` (campo multipart `file`) | HTTP Basic | `verdict` (`OK`/`DEFECTO`), `confidence`, `mode`, `image_size`, `inference_ms` y trazabilidad adicional |

En modo (a) no se devuelven `detections`. Una captura no inspeccionable (sin hoja, varias, baja confianza, forma o tamaño dudosos) devuelve **HTTP 422** sin veredicto: el sistema prefiere no opinar a inventar un resultado. Otros errores: 401 credenciales, 413 archivo grande, 429 inferencia ocupada. `confidence` es un índice **no calibrado** de separación del umbral, no una probabilidad de acierto.

**Pipeline de dos etapas entrenadas.**

```
foto → [etapa 1] localizador entrenado de la hoja (rechaza capturas no inspeccionables)
     → ventanas de 48×48 sobre la hoja
     → características WideResNet50-2 congelada (1536 dimensiones por ventana)
     → [etapa 2] clasificador entrenado con defectos sintéticos
     → veredicto OK/DEFECTO + registro (hashes de imagen y de modelos, tiempos, versión)
```

El detector de anomalías original (2 referencias, umbral 1.2827057838) se sigue calculando como apoyo (`anomaly_score`, `anomaly_verdict`); `VERDICT_SOURCE=anomaly` lo restablece como fuente del veredicto. Detalle del contrato, ajuste y estudios previos: `docs/DETALLE_TECNICO.md`.

## 3. Resultados y casos de fallo

**Tiempo por pieza, medido en una GPU NVIDIA T4** (Kaggle, 4 núcleos de CPU, 3 repeticiones tras calentamiento; `evidence/benchmark_pipeline_*.json`, `scripts/benchmark_pipeline.py`, `docs/benchmark_gpu_kaggle.ipynb`):

| Foto (1600×1200) | Ventanas | GPU T4 | Solo CPU (4 núcleos) |
|---|---|---|---|
| DSC00437 (hoja estándar) | 57 | **3.0 s** | 9.0 s |
| DSC00485 (hoja grande) | 597 | **5.9 s** | 68.4 s |

Limitación de esta medición: el veredicto vino del detector de anomalías (`defect_classifier: null` en los JSON); el clasificador, que opera sobre los mismos vectores, no se midió y se medirá en el piloto. La CPU de dos núcleos de un Docker de escritorio llegó a superar 3 minutos con la foto grande: por eso la propuesta incluye un nodo con GPU y una meta de **menos de 10 s por pieza**.

**Métricas de modelos (solo sintéticas u optimistas, no industriales).** El localizador alcanzó IoU 0.898 sobre cinco fotos de examen de una sola sesión. El clasificador obtuvo AUROC por ventana 0.959 y exactitud balanceada 0.95 **sobre defectos dibujados y de la misma sesión**. No se reporta exactitud, sensibilidad ni AUROC industrial.

**Casos donde el demo falla (se muestran, no se ocultan).**

1. El clasificador da `OK` en la única foto real con defecto visible (DSC00462) y `DEFECTO` en DSC00455.
2. El detector de anomalías cambia PC08_164 de `OK` a `DEFECTO` al reducir el brillo a ×0.8 (`evidence/v051_PC08_164_brightness_repro.json`).
3. DSC00440 pasa el localizador siendo un fotograma de afilado, no una pieza de inspección.
4. Capturas sin hoja inspeccionable devuelven 422 (`DSC00500`).

## 4. Esquema de implementación en planta

```
 Final de PC08 (enderezado)                     Red local de planta
┌──────────────────────────────┐               ┌────────────────────────────┐
│ ① Operario de QA coloca el   │               │ ④ Nodo de cómputo con GPU │
│   machete en la cuna con     │   GigE        │   (servicio de inspección, │
│   tope y regla               │ ───────────►  │   sin depender de Internet)│
│ ② Cámara cenital de 5 MP,    │               │ ⑤ Registro: foto, fecha,   │
│   obturador global, luz      │               │   hora, estación, modelo   │
│   difusa y rasante constante │               │   y veredicto              │
│   dentro de cabina opaca     │ ◄───────────  │ ⑥ Tablero de calidad       │
│ ③ Pantalla táctil: OK /      │   veredicto   │   (consulta de QA)         │
│   DEFECTO / Repetir captura  │               └────────────────────────────┘
└──────────────────────────────┘
```

Quién opera: QA. Dónde: al final de PC08, sin detener la línea. Dispositivo de captura: cámara cenital fija en cabina. Dónde corre el modelo: nodo en la planta. Qué ve el operario: `OK`, `DEFECTO` o «Repetir captura». Lo marcado `DEFECTO` o «Repetir» pasa a revisión de QA, que confirma y alimenta el reentrenamiento. La decisión final sigue siendo humana. Diagrama gráfico: Figura 2 del informe.

## 5. MLOps

**CI (en cada push y PR) — `.github/workflows/ci.yml`:** `ruff check .`, `pytest` en Ubuntu y Windows (con reporte JUnit como artefacto) y `docker build`. **Estado: ejecutado en GitHub Actions.** Las 6 ejecuciones (pushes del 2 y 3 de diciembre de 2026, incluida la etiqueta `v0.6.7`) terminaron en verde; se ven en la pestaña *Actions* del repositorio. Las pruebas que necesitan pesos se omiten cuando faltan, para que el CI funcione sin los `.pt` (v0.6.7).

**CD (despliegue de una versión nueva sin tumbar el servicio) — propuesta, no implementada:** el compose actual levanta un solo servicio. El procedimiento propuesto es: construir la imagen etiquetada con el SHA del commit, arrancar el candidato en un segundo contenedor y puerto, esperar `/health` y una prueba de humo con `examples/`, cambiar el proxy al candidato, conservar el contenedor anterior y revertir el proxy si hay errores.

**Versionado: dado un veredicto, con qué versión se produjo.** Código por commit y *release*; modelos por SHA-256 y manifiesto (`models/*manifest.json`), verificados al arrancar (`scripts/fetch_model.py` y el arranque rechazan un hash distinto); datos por hashes e identificadores (`data/audit/`). Cada respuesta de `/predict` lleva los identificadores de modelo, datos y política. **No se usa DVC ni MLflow**: se propone adoptar DVC para datos y un registro de modelos en el mes 5. Rollback mínimo: recuperar juntos el release de código y el checkpoint con su manifiesto anteriores y reiniciar. Los modelos nuevos se guardan como archivo y manifiesto nuevos, nunca sobrescribiendo el vigente.

**Reentrenamiento.**

| Elemento | Política |
|---|---|
| Disparadores | Revisión mensual; cambio de cámara, luz, pieza o proceso; 50 piezas nuevas etiquetadas por QA (cifra de trabajo, no garantía estadística); cambio persistente de puntuación, cobertura o tasa de «Repetir captura» |
| Datos | Solo etiquetas confirmadas por QA (humano en el bucle). Nunca se entrena con predicciones del propio sistema. Se registran pieza, máquina, lote, sesión y vistas |
| Sin fuga | División por máquina física y por pieza/sesión; fotos de una misma pieza nunca quedan en particiones distintas. Si solo hay una máquina, se declara la limitación |
| Compuerta *champion/challenger* | El candidato se compara con el modelo vigente en validación y en un conjunto de prueba **fijo** confirmado por QA. Solo se promueve si cumple los límites de omisiones, falsos rechazos y latencia **acordados con QA antes de ver los resultados**; hoy IMACASA no ha definido esos límites, por lo que no se inventa un valor |
| Despliegue | Piloto en sombra (sin rechazo automático) antes de operar; promoción con el procedimiento de CD y rollback descritos arriba |

**Monitoreo.** Implementado: registro por solicitud (ID, hora UTC, hash de imagen, versiones, puntuación, umbral, cobertura, latencia, veredicto; sin contraseñas ni imágenes; rotación de 5 MB × 3) y `python -m scripts.summarize_logs logs/predictions.jsonl`, que resume tasas predichas, cercanía al umbral, cobertura y latencia. El ejemplo entregado proviene de pruebas locales. Propuesto: tablero central y alertas. La tasa predicha de `DEFECTO` no es la tasa real de defectos.

## 6. Plan a 6 meses

| Mes | Entregable | Responsable | Condición para avanzar |
|---|---|---|---|
| 1 | Catálogo de defectos y tolerancias firmado con QA; metas acordadas; compra del equipo | IMACASA (Calidad, Compras) · Equipo | Catálogo firmado y pedido emitido |
| 2 | Cabina fabricada; cámara, luz y nodo instalados; servicio en la red local; tiempo por pieza medido | IMACASA (Mantenimiento) · Equipo | Captura repetible y tiempo por pieza < 10 s |
| 3 | ~1,000 machetes (2,000 imágenes); ≥ 250 defectuosos tomados del descarte y de piezas retenidas, validados por QA; modelo v1 | Operación y QA · Equipo | Datos separados por máquina y lote; modelo v1 medido contra el criterio de QA |
| 4 | Piloto en sombra: el sistema opina sin rechazar; QA compara; tablero activo | QA · Equipo | Falsas alarmas y omisiones medidas contra las metas |
| 5 | Reentrenamiento con casos confirmados; el nuevo modelo reemplaza al vigente solo si supera el criterio en el conjunto fijo; reversa probada | Equipo · QA | Modelo aprobado por QA |
| 6 | Operación supervisada en PC08 (QA decide); informe de resultados y retorno; diseño de réplica | Gerencia · QA · Equipo | Decisión de gerencia: replicar |
| 7–9 | Réplica en PC10 y PC12 con su propio catálogo y modelo | IMACASA · Equipo | Resultados de PC08 |

**Riesgos y mitigación.** Pocos defectos reales → los defectuosos salen del descarte y de las piezas retenidas por QA desde el mes 1; si la tasa de defectos es baja, el mes 3 se extiende hasta reunirlos, y mientras tanto se detectan piezas «distintas a las buenas». Reflejos del acero pulido y luz de planta → cabina cerrada con luz constante, medido antes de aprobar. Tiempo de respuesta y falsas alarmas → nodo con GPU, piloto en sombra y metas acordadas antes de ver resultados. **IMACASA aporta:** acceso a la línea y a las piezas, ≈ 250 h de QA y operación, taller para fabricar la cabina, espacio, energía y red, y un responsable con autoridad para aprobar el catálogo de defectos.

## 7. Hardware, software y costos

Precios de lista en USD, sin impuestos ni envío, consultados en diciembre de 2026, con fuentes y cálculo de horas en el anexo del informe. Los rangos son estimaciones del equipo; la compra requiere cotización local, y IMACASA debe recabar sus datos reales (reclamos, producción, tarifas) para afinarlos. El IVA y el flete se calcularon sobre todo el equipo (criterio prudente); los aranceles los confirma un agente aduanal.

| Rubro | Base | Rango |
|---|---|---|
| Cámara industrial 5 MP GigE, lente 12 mm, iluminación difusa y rasante | 1,550 | 980 – 2,230 |
| Cabina con cuna y tope (taller de IMACASA, materiales) | 800 | 400 – 1,200 |
| Nodo de cómputo industrial con GPU | 2,500 | 1,430 – 4,970 |
| Pantalla táctil, red industrial y respaldo eléctrico | 900 | 550 – 1,400 |
| Software (código abierto, sin licencias) | 0 | 0 |
| Flete, seguro e IVA 13 % de importación del equipo | 1,495 | 870 – 2,550 |
| Instalación y puesta en marcha | 600 | 400 – 800 |
| Ingeniería (≈ 300 h × 20 USD) | 6,000 | 3,750 – 12,000 |
| Personal de IMACASA (≈ 250 h) y cómputo de entrenamiento | 1,550 | 1,050 – 2,050 |
| Capacitación de QA, operación y mantenimiento | 250 | 150 – 400 |
| Imprevistos (10 %) | 1,565 | 960 – 2,760 |
| **Total del piloto en PC08 (una vez)** | **17,210** | **10,540 – 30,360** |
| Operación anual: mantenimiento, soporte remoto (4 h/mes) y seguro | 1,625 | 870 – 3,160 |

Cada estación adicional (PC10 o PC12) cuesta ≈ 13,200 USD; tres estaciones, ≈ 43,600 USD. **Retorno** (supone USD 50 por reclamo, dato nuestro y no de IMACASA, descuenta la operación anual y cuenta los meses desde la operación supervisada, mes 6; depende además de la tasa de detección, que el piloto mide): con 15 reclamos evitados al mes la inversión se recupera en ≈ 28 meses, con 30 en ≈ 13 y con 60 en ≈ 6. No hay datos de producción ni de reclamos de IMACASA: en el mes 1 se le solicitan (reclamos del último año con su costo, piezas por turno, tarifas de QA y mantenimiento, medidas del machete más largo) para reemplazar estos supuestos.

**Software:** Python 3.12, PyTorch, FastAPI, Docker/Compose, OpenCV; el software de la cámara (Basler pylon) es gratuito. **Cómputo:** CPU para pruebas; GPU (T4 medida) para la meta de < 10 s. El kit de desarrollo tipo Jetson sirve para pruebas, no como nodo definitivo.

## 8. Estimación de datos

Supuesto base, a validar con QA en el mes 1: **1,000 machetes físicos** (2,000 imágenes, ambas caras), de los cuales **250 con defecto**. Las cantidades por defecto son supuestos de trabajo: la taxonomía real la define IMACASA. División **por máquina física**, nunca por foto.

| Defecto (supuesto) | Piezas OK | Piezas con defecto | Entrenamiento | Validación | Prueba | Argumento |
|---|---|---|---|---|---|---|
| Golpes / abolladuras | — | 70 | 42 | 14 | 14 | Defecto frecuente en el enderezado; marca de mayor tamaño |
| Rayas / marcas profundas | — | 60 | 36 | 12 | 12 | Visibles con luz rasante |
| Óxido / manchas | — | 50 | 30 | 10 | 10 | Cambio de color/textura |
| Rebabas / filo irregular | — | 40 | 24 | 8 | 8 | Requiere resolución alta del borde |
| Grietas / fisuras | — | 30 | 18 | 6 | 6 | Poco frecuentes; mínimo viable |
| **Piezas con defecto** | | **250** | **150** | **50** | **50** | |
| **Piezas OK** | **750** | | **450** | **150** | **150** | Variedad de turnos, lotes y brillo |
| **Total piezas** | 750 | 250 | 600 | 200 | 200 | × 2 caras = 2,000 imágenes |

Qué se puede concluir con estas cantidades: en la prueba con 50 defectos, un acierto de 50 de 50 permite afirmar, con 95 % de confianza, un recall de al menos ≈ 94 % (regla de tres). Por tipo de defecto solo hay entre 6 y 14 piezas de prueba: con 6 de 6 aciertos el límite inferior es ≈ 61 %, así que el recall por tipo tendrá un intervalo amplio y se reportará como tal. Referencias: los conjuntos de detección de anomalías industriales, como MVTec AD (5,354 imágenes, 15 categorías) [Bergmann et al., 2021, *Int. J. Computer Vision* 129, 1038–1059](https://link.springer.com/article/10.1007/s11263-020-01400-4), se apoyan en cientos de imágenes buenas por categoría; no se transfieren sus métricas a IMACASA. Punto de partida real hoy: de 200 fotos de PC08 solo ≈ 25 muestran una hoja utilizable, no hay defectos reales confirmados y no hay taxonomía de IMACASA (`data/audit/`).

## 9. Tres estaciones

PC08 es la única estación implementada. PC10 (montaje) y PC12 (inyectado) usan la **misma arquitectura** con su propio modelo, catálogo de defectos y umbrales; ninguna decide por otra ni reutiliza umbrales. Un coordinador futuro asociaría `piece_id`, `station_id`, `capture_id`, `model_version` y `data_version`, y consolidaría los tres registros en un solo tablero de calidad con trazabilidad de la línea. `/info` declara PC10 y PC12 como «solo diseño».

```
 PC08 enderezado ─┐
 PC10 montaje ────┼─► registro por pieza (foto, estación, modelo, veredicto) ─► tablero de calidad único
 PC12 inyectado ──┘      cada estación: cámara + cabina + nodo + su propio modelo
```

## 10. Estado del proyecto

| Elemento | Estado |
|---|---|
| Servicio FastAPI, contrato, autenticación, Docker, interfaz | Hecho. Docker CPU en Windows con v0.6.7 (2026-12-03): `/health` 200, `/info` 401 sin credenciales y 200 con ellas, `/predict` 200 con `OK` y el clasificador cargado; 26.6 s en una CPU de escritorio |
| Pipeline de dos etapas con modelos entrenados | Hecho; entrenado con datos sintéticos y de una sola sesión |
| Medición de latencia en GPU T4 | Hecha (sección 3), sin el clasificador |
| CI en GitHub | Ejecutado: 6 ejecuciones en verde (ruff, pytest en Ubuntu y Windows y docker build) |
| Túnel público (ngrok) | Probado desde otra red el 2026-12-04: `/health` 200, `/info` 401 sin credenciales y 200 con ellas, `/predict` 200 con `OK` y el clasificador cargado (≈ 12 s en CPU). El túnel debe estar encendido durante la evaluación |
| Pesos en *Release* de GitHub (`model-v0.6.7`) | Publicado y verificado: `scripts/fetch_model.py` descargó los tres modelos y sus SHA-256 coincidieron (repositorio privado, con token) |
| `INICIAR.bat`, `PROBAR.bat`, `DETENER.bat` | Escritos. En un Windows 11 con el *Control inteligente de aplicaciones* activo el sistema los bloquea (no tienen firma); en ese caso se usan los comandos de la sección 1 (`python scripts/setup_local.py` y `docker compose up --build -d`), que sí se ejecutaron con éxito |
| DVC / MLflow, CD sin interrupción, tablero y base de datos | Propuestos; no implementados (el prototipo guarda un registro por inspección en archivo) |
| Métricas sobre defectos reales de IMACASA | No existen; requieren los datos del plan |
| Informe a IMACASA | `Reporte_IMACASA_v2` (3 páginas + anexo) |

Más detalle, comparado punto por punto con la rúbrica: `docs/RELEVO_ESTADO_VS_RUBRICA.md` y `docs/GUIA_PASO_A_PASO_EQUIPO.md`.

## 11. Interfaz

Acceso con usuario y contraseña; una guía de condiciones para tomar la foto; carga de una imagen; un solo botón **Inspeccionar automáticamente**; y el resultado (`OK`, `DEFECTO` o **Repetir captura**) con sus métricas: región, puntuación del clasificador y umbral, detector de apoyo, tiempo y cobertura. El contorno azul es la hoja localizada, no una caja de defecto. Capturas en `evidence/interfaz_v051_*.png`.

## 12. Estructura y fuentes

- `app/`: motor, API e interfaz servida por el mismo proceso. `models/`: manifiestos y política (los `.pt` se descargan). `scripts/`: entrenamiento, evaluación, benchmark, monitoreo. `docs/`: arquitectura, plan de datos, guías y notebooks de Kaggle. `evidence/`: resultados registrados. `tests/`: contrato, entradas inválidas, trazabilidad. `examples/`: fotos y casos de prueba.
- No publicar `.env` ni logs. Subir imágenes de la empresa solo con autorización. Las 200 fotos originales van en `datos_originales/` (fuera de Git).

Fuentes: [PatchCore (CVPR 2022)](https://www.amazon.science/publications/towards-total-recall-in-industrial-anomaly-detection) · [implementación oficial](https://github.com/amazon-science/patchcore-inspection) · [MVTec AD](https://link.springer.com/article/10.1007/s11263-020-01400-4) · [WideResNet50-2 en torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html) · [HTTP Basic en FastAPI](https://fastapi.tiangolo.com/advanced/security/http-basic-auth/) · [pylon (Basler)](https://baslerweb.com/en/software/pylon/pylon-viewer).
