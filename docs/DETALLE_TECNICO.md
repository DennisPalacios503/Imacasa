# Detalle técnico histórico del demostrador (v0.5 → v0.6)

> Este archivo conserva el README técnico anterior sin cambios de fondo: contrato de la API, ajuste del detector de anomalías, estudio del candidato y monitoreo mínimo. Algunas frases mencionan versiones anteriores (0.5.x); la versión vigente es **0.6.7** y el resumen actual está en el `README.md` de la raíz.


Servicio de la estación **PC08**, versión de aplicación **0.5.1** (ver `CHANGELOG.md`), modo **A**: veredicto experimental por captura, con inferencia real de un modelo experimental. No es un detector industrial validado. **Estado verificable de cada afirmación: `docs/ESTADO_Y_ALCANCE.md`.** Guía de GPU: `docs/GUIA_GPU_KAGGLE_T4.md`. Guion de presentación: `docs/GUION_PRESENTACION.md`. El flujo es imagen → localización/validación de captura → características → distancia → regla provisional → respuesta.

**Trabajo en equipo y GPU:** consultar [Portabilidad y GitHub](docs/PORTABILIDAD_Y_GITHUB.md). **Control de entrega:** consultar [Matriz de rúbrica](docs/MATRIZ_RUBRICA.md). CPU es el modo predeterminado; para NVIDIA usar el archivo adicional `compose.gpu.yaml`. El mismo checkpoint se usa en ambos casos, con rendimiento distinto.


## Operación de estación v0.6: localizador entrenado + clasificador sintético

**Interfaz.** Acceso con usuario y contraseña; una guía de condiciones para tomar la foto; carga de una imagen; un solo botón **Inspeccionar automáticamente** (arriba de la imagen); y el resultado (`OK`, `DEFECTO` o **Repetir captura**) con sus métricas: región, puntuación del clasificador y umbral, detector de anomalías de apoyo, tiempo y cobertura. El contorno azul es la hoja localizada, no una caja de defecto. Se quitaron los botones de simulación, el panel de evidencia, la comprobación de encuadre y la trazabilidad técnica.

**Pipeline.** Foto → localizador entrenado (`models/localizador_hoja.pt`) → ventanas 48×48 → WideResNet50-2 congelada → clasificador entrenado con defectos **sintéticos** (`models/clasificador_defectos.pt`) → veredicto `OK`/`DEFECTO`. El detector de anomalías contra 2 referencias sigue calculándose (`anomaly_score`, `anomaly_verdict`). Sin los archivos de los dos modelos nuevos, la API usa el localizador geométrico y el detector anterior. `VERDICT_SOURCE=anomaly` fuerza el detector anterior.

**Rechazos.** Una captura sin hoja, con varias, de baja confianza o de forma/tamaño dudosos devuelve HTTP 422 `CAPTURE_NOT_INSPECTABLE`, sin veredicto: el contrato fija `verdict` en `OK` o `DEFECTO`. La interfaz muestra **Repetir captura**, nunca OK por falta de pieza.

**Alcance.** El localizador se ajustó a pocas fotos de una sola sesión con máscaras automáticas revisadas a ojo; el clasificador se entrenó con defectos dibujados por el equipo. Demuestran el mecanismo y no miden desempeño sobre defectos reales de IMACASA. Detalle y casos de fallo en `docs/ESTADO_Y_ALCANCE.md`.

- `POST /locate`, autenticado, entrega ubicación y tiempo sin ejecutar la clasificación. `/predict` acepta `region_mode=auto` (predeterminado), `manual` o `full_frame`; un polígono explícito conserva precedencia y un PNG con alfa conserva su máscara.
- `app/capture_profile.json` versiona las reglas del localizador geométrico de respaldo; los criterios del localizador entrenado viajan en `/info`. Son parámetros experimentales, no tolerancias industriales.

```sh
python -m scripts.evaluate_capture
```

Esta prueba ejecuta la red real sobre dos composiciones aceptadas, comprueba un rechazo por geometría y prueba las siete fotos originales con fondo complejo. El resultado está en `evidence/automatic_capture_results.json`. Los pesos y el umbral no cambiaron. Las composiciones aceptadas recuperaron exactamente sus máscaras de construcción y puntuaciones previas; esto no demuestra calidad de segmentación en capturas reales. Para pasar a piloto hay que capturar referencias reales con la cámara/luz/escala definitivas y volver a ajustar/calibrar.

No se implementó control de banda, sensores, PLC ni un ciclo industrial de 1–2 segundos. El localizador y el detector de anomalías son etapas separadas; los tiempos del segundo siguen dependiendo de CPU/GPU y superficie analizada.

Fuente técnica: [segmentación por color en OpenCV](https://docs.opencv.org/4.x/da/d97/tutorial_threshold_inRange.html). Nuestra variante usa distancia de color Lab y controles geométricos, no un modelo de segmentación supervisado.

## Inicio con Docker

Estado: Docker Compose CPU fue ejecutado por el equipo con v0.4 (2026-11-30). Para v0.5.x **hay que reconstruir** (`docker compose down` y `docker compose up --build -d`) y volver a verificar; la ruta GPU no se ha ejecutado.

Requisitos: Docker Desktop funcionando, Python para generar credenciales (o completar `.env` manualmente) y varios GB libres para dependencias e imágenes de contenedor. La descarga de dependencias requiere Internet; la inferencia no descarga pesos.

1. Descomprimir el paquete completo y abrir una terminal en `pc08-demo`.
2. Ejecutar `python scripts/setup_local.py`. Alternativa: copiar `.env.example` como `.env` y establecer una contraseña no vacía.
3. Comprobar que `models/modelo_v2.pt` está presente. El paquete completo lo incluye; Git lo excluye por tamaño. `models/manifest.json` registra su SHA-256 y procedencia.
4. Ejecutar `docker compose up --build -d`.
5. Verificar `docker compose logs --tail 50` y abrir **http://localhost:8000**.
6. Ingresar con las credenciales del archivo `.env`.
7. Subir `examples/captura_cruda_DSC00437.jpg` y pulsar **Inspeccionar automáticamente**: debe dar `OK`. Con `examples/sintetico_DSC00437_defectos.png` debe dar `DEFECTO` (defectos dibujados). Con `examples/captura_cruda_rechazada_DSC00500.jpg` debe pedir **Repetir captura** (HTTP 422). Atajo en Windows: `INICIAR.bat` y `PROBAR.bat`.

En CPU, una inspección puede tardar decenas de segundos según el equipo. Un solo trabajador evita duplicar el modelo y el banco en memoria. Solo se procesa una petición de inferencia a la vez; otras reciben 429 para reintentar. Los 35 ms del Checkpoint no son un rendimiento demostrado.

### Qué hace la región

La estación v0.5 procesa imágenes RGB con localización automática sobre fondo controlado; una toma incompatible se rechaza y se debe repetir. La API conserva `roi`, PNG con transparencia (alfa >127) y `region_mode=full_frame` únicamente para depuración técnica. El servicio nunca consulta el nombre ni el hash para escoger el veredicto. Los ejemplos conservan dimensiones y llevan una máscara manual solo para reproducir el experimento; la máscara no etiqueta defectos.

Las ventanas excluyen algunos bordes y no permiten evaluar rebabas, torsión ni tolerancias. La interfaz de estación no presenta controles manuales al operador.

## Prueba del profesor

Con el contenedor en marcha, ejecutar `ngrok http 8000`. El túnel lo levanta el equipo en su computadora y se probó el 2026-12-04 desde otra red (las cuatro llamadas dieron lo esperado). Mantener la terminal activa y comprobar su URL HTTPS desde otro dispositivo. El dominio puede cambiar: colocar el vigente y las credenciales de demostración en la portada de la entrega privada.

En PowerShell usar `curl.exe`:

```sh
curl -i https://TU-TUNEL/health
curl -i https://TU-TUNEL/info
curl -i -u USUARIO https://TU-TUNEL/info
curl -i -u USUARIO -F "file=@examples/PC08_159.png" https://TU-TUNEL/predict
```

`curl -u USUARIO` solicita la contraseña, evitando dejarla en el historial. Resultados esperados: 200 con `{"status":"ok"}`, 401 sin autenticación y 200 con autenticación válida. `/predict` recibe el campo multipart **file**. Para una foto nueva puede añadirse `roi` como JSON `[[x,y],...]`, mínimo tres puntos. La prueba de solo `file` funciona con los PNG de `examples/` y con las capturas crudas `examples/captura_cruda_DSC00437.jpg` y `..._DSC00485.jpg` (el localizador entrenado encuentra la hoja). `examples/captura_cruda_rechazada_DSC00500.jpg` es el caso de fallo documentado: devuelve 422 `CAPTURE_NOT_INSPECTABLE`, porque es un fotograma de la secuencia de afilado sin hoja inspeccionable. El contrato del enunciado fija `verdict` en `OK` o `DEFECTO`, por eso una captura no inspeccionable no recibe veredicto.

## Contrato

`GET /health`: sin autenticación. El proceso no completa su arranque si falta el modelo o las credenciales.

`GET /info`: Basic Auth; equipo, estación, versión, modo, modelo, timestamp, hashes y límites.

`POST /predict`: Basic Auth; `verdict`, `confidence`, `mode`, `image_size`, `inference_ms` y trazabilidad adicional. No incluye `detections` ni `label` porque el modo es A. La nueva `localization.bbox` ubica la superficie candidata, no un defecto. `image_size` describe dimensiones después de aplicar orientación EXIF. `inference_ms` mide decodificación, región e inferencia dentro del servicio; no incluye carga de pesos, transferencia de red ni espera del cliente.

`confidence` es **un índice no calibrado de separación del umbral**, requerido por el contrato; no es probabilidad de acierto. Fórmula: `0.5 + 0.5*(1-exp(-abs(score-threshold)/threshold))`. Se identifica mediante `confidence_kind`; la interfaz evita presentarlo como porcentaje de calidad. No usarlo para decisiones industriales.

Errores: 401 credenciales; 422 imagen/región inválida o sin ventanas; 413 archivo vacío/grande (vacío: 422); 429 inferencia ocupada. PNG/JPEG, hasta 12 MB, 4096 píxeles por lado, un máximo de 16 megapíxeles totales (una imagen de 4096×4096 se rechaza) y 2500 ventanas. **Escala:** las ventanas son de 48×48 px y las fotos de referencia miden 1600×1200; una cámara de mayor resolución exige fijar la escala/distancia o reescalar de forma consistente y volver a calibrar, porque cambiar la escala cambia las puntuaciones. Para una exposición prolongada añadir límite de cuerpo y tasa en proxy; el control Content-Length de esta demo no sustituye un límite de streaming frente a clientes hostiles.

## Modelo y honestidad de la demostración

WideResNet50-2 preentrenado en ImageNet, congelado; medias de layer2/layer3 por ventana de 48×48 ampliada a 224×224; vecino más cercano al banco de dos referencias provisionales. Variante inspirada en PatchCore, no implementación oficial. No se entrenó un YOLO ni un clasificador multiclase.

Umbral: **1.2827057838439941**, máximo p95 de seis controles cruzados (dos referencias, tres brillos). `DEFECTO` si el p95 de ventanas lo supera; en otro caso `OK`. Regla exploratoria seleccionada después de observar controles; no validada en conjunto independiente.

| Ejemplo | Salida v2 esperada | Interpretación correcta |
|---|---|---|
| PC08_159 | OK | No supera el umbral; no certifica conformidad. |
| PC08_162 | DEFECTO | Desviación visual; puede responder a apariencia/iluminación. |
| PC08_164 | OK | Omite una anomalía superficial candidata; caso fallido que debe mostrarse. |

**Un ejemplo con salida DEFECTO no es un defecto real confirmado.** El requisito de evidencia con defecto real sigue pendiente de sustento. No afirmar cumplimiento industrial ni precisión medida. Las siete imágenes pueden compartir piezas; no reportar accuracy, AUROC ni sensibilidad industrial. La sensibilidad de PC08_164 al brillo está registrada en los resultados de Kaggle.

## Desarrollo y pruebas

Python 3.12:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
ruff check .
pytest -q
python -m scripts.smoke_real
```

Las pruebas de contrato usan un doble de prueba explícito; la aplicación de producción nunca lo selecciona. `scripts.smoke_real` carga el checkpoint y ejecuta los tres ejemplos; compara el p95 con Kaggle con tolerancia absoluta 0.01 y guarda evidencia local. No necesita credenciales reales: crea unas temporales dentro del proceso. No confundir los tiempos locales con mediciones de T4.

La CI configurada ejecutará linter, pruebas de contrato y construcción Docker en cada push/PR. Queda activa al subir el código a GitHub. No se afirma haber ejecutado GitHub Actions antes de publicar el repositorio. El modelo se monta en ejecución: no se descarga un modelo ficticio ni se oculta la falta del archivo durante el arranque.

### Inicio sin Docker para desarrollo — ruta comprobada

Con el entorno activado y dependencias instaladas, ejecutar `python scripts/setup_local.py` y después `python -m scripts.run_local`. Abrir http://localhost:8000 y usar las credenciales de `.env`. Esto permite desarrollar, pero **no sustituye** la verificación Docker requerida para la entrega. El programa valida el hash del checkpoint contra el manifiesto antes de cargarlo.

## Estructura

- `app/`: motor y API, interfaz local servida por el mismo proceso.
- `models/`: checkpoint propio, manifiesto y regla provisional.
- `examples/`: superficies en PNG con alfa, incluidas para las pruebas de solo archivo.
- `evidence/`: resultados reales y validaciones registradas.
- `tests/`: autenticación, contrato, entradas inválidas, trazabilidad y regla.
- `docs/`: arquitectura y operación futura.

No publicar `.env` ni logs. El ZIP completo incluye los pesos; para GitHub conservarlos en un release/almacén autorizado y verificar el hash, no forzar su subida al repositorio normal. Subir imágenes empresariales solo con autorización correspondiente; el paquete se entrega localmente.

Fuentes: https://github.com/amazon-science/patchcore-inspection ; https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html ; https://fastapi.tiangolo.com/advanced/security/http-basic-auth/


## Ajuste reproducible y prueba de que la inferencia es real

Aplicación v0.5, checkpoint v0.2 conservado. No se cambió el umbral para hacer pasar ejemplos. El ajuste es no paramétrico: calcula un banco de características de dos referencias; no aplica gradientes a la red ImageNet. El mismo `VisionEngine.encode` se usa al ajustar y al predecir, para evitar preprocesamientos divergentes. El flujo v0.5 reduce transferencia y visualización de evidencia por ventana en la interfaz de operación; no altera el cálculo del modelo ni promete menor latencia de inferencia.

```sh
python -m scripts.fit_model --output runs/rebuild
python -m scripts.evaluate_model
```

El primer comando verifica hashes de las siete fotos, utiliza únicamente las dos referencias para construir el banco y deriva un umbral de seis controles cruzados. Excluye la propia referencia del banco de cada control. Guarda un checkpoint real, manifiesto, política y resultados en una carpeta nueva. No sobrescribe ni promueve el modelo activo. Para repetir, usar otra carpeta de salida. El extractor se recupera del checkpoint entregado: no necesita descargar ImageNet ni aprender con datos de exploración.

El segundo ejecuta cinco fotos por la API con pesos reales, compara con Kaggle, comprueba que el p95 se reconstruye desde distancias de ventanas, repite una foto cambiando su nombre y prueba por separado los bancos de ambas referencias. Su evidencia queda en `evidence/evaluation_real.json`. No es una evaluación de exactitud industrial: faltan etiquetas y prueba independiente.

`evidence/fit_results.json` conserva la reconstrucción ejecutada. Las fotos mínimas y su selección están en `data/pc08`; `data/audit` contiene el manifiesto de las 200 fotos auditadas, no las 200 imágenes. Las siete fotos no son siete piezas confirmadas ni siete muestras de prueba independientes.

## Evidencia visual y trazabilidad

La interfaz v0.6.x muestra solo el resultado y sus métricas (ver arriba). La trazabilidad completa sigue en la respuesta JSON de `/predict`. El mapa de distancias, la comprobación de encuadre y los botones de simulación ya **no** forman parte de la interfaz; `evidence=true` sigue disponible por API. **No son cajas de defecto y no declara modo B.** No existe un umbral por píxel validado. Las ventanas tampoco cubren todos los bordes. La respuesta de la API con `evidence=true` incluye distancia y referencia más cercana de cada ventana; el JSON descargable desde la interfaz no la incluye.

La API mantiene el contrato de modo A. El campo opcional multipart `evidence=true` agrega `window_evidence`, sin agregar `detections`. Cada respuesta identifica modelo, datos, política y hashes. El hash de la política también se valida al arrancar. Los logs omiten la lista extensa de ventanas; el JSON descargado sí la conserva.

El motor usa `channels_last` para las convoluciones, manteniendo pesos, tamaño de entrada y regla. `CHANNELS_LAST=0` permite comparar con la disposición anterior. La diferencia de velocidad depende del hardware; no se promete aceleración universal.

## Entrega y responsabilidades

Dockerfile, Compose y workflow se conservan como base para que el equipo los implemente y compruebe. Docker, GitHub Actions y el túnel público se ejecutaron y comprobaron (CI en verde, contenedor y túnel con las cuatro llamadas); no hay GPU local, y la medición en GPU se hizo en una T4 de Kaggle. El README no sustituye el informe final exigido por la rúbrica.

Fuentes de la revisión: [PatchCore, CVPR 2022](https://www.amazon.science/publications/towards-total-recall-in-industrial-anomaly-detection), [implementación oficial](https://github.com/amazon-science/patchcore-inspection), [memoria channels-last en PyTorch](https://docs.pytorch.org/tutorials/intermediate/memory_format_tutorial.html). No se transfieren métricas de MVTec a IMACASA.


## Comparación experimental de candidato

`python -m scripts.study_candidate` contrasta la distancia actual con una variante que normaliza los vectores a longitud uno. Calibra ambas con los mismos controles cruzados, evalúa las cinco fotos exploratorias originales y somete el caso fallido conocido PC08_164 a brillo 0.8/1.0/1.2. Es una prueba acotada, no un concurso de exactitud: no tenemos verdad de terreno ni conjunto independiente. Guarda resultados en `evidence/candidate_study.json` y nunca cambia el modelo activo.

`python -m scripts.compare_runtime --repeats 3` compara disposición original y channels-last de forma alternada, excluyendo una pasada de calentamiento por configuración. No ejecutar otra inferencia simultáneamente si se quieren interpretar los tiempos.

Las limitaciones escritas dentro de `models/politica_demo.json` son históricas del experimento v0.2: donde dicen que no existía contrato completo, esa restricción fue resuelta por esta aplicación. Se conserva el archivo exacto para mantener su hash y la trazabilidad de la evaluación; la ausencia de confianza calibrada sí continúa vigente.


## Monitoreo mínimo implementado

```sh
python -m scripts.summarize_logs logs/predictions.jsonl
```

Produce `evidence/monitoring_summary.json`: número de solicitudes, hashes de imágenes, tasas de avisos predichos y cercanía al umbral, cobertura, latencia y versiones. El ejemplo entregado procede de pruebas locales, no de producción. No llamar a su tasa predicha “tasa real de defectos”, ni a hashes únicos “machetes físicos”. Investigar cambios persistentes antes de reentrenar; no automatizar etiquetas a partir de las propias predicciones.


## Reconstrucción de los ejemplos de presentación

`python -m scripts.make_examples` genera los tres PNG en una carpeta nueva `runs/generated_examples`, usando las fotos y polígonos auditados. Se comprobó que coinciden byte a byte con los ejemplos entregados. `examples/provenance.json` vincula cada PNG con su foto de origen y máscara. La máscara delimita superficie; no fue anotada como defecto.

En la revisión local, la candidata L2 mantuvo los cinco veredictos originales y no corrigió la inestabilidad por brillo de PC08_164. No fue promovida. La comparación de memoria en PC08_159, tres repeticiones medidas por configuración tras calentamiento, dio medianas 8.91 s (original) y 8.58 s (channels-last). Es una diferencia pequeña en una sola imagen/equipo, sin significancia estadística demostrada ni garantía en otros dispositivos.
