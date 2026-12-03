---
title: "PC08 · Relevo del proyecto: qué hicimos, qué falta y qué cumple la rúbrica"
subtitle: "Versión 0.6.7 · 2026-12-02 · comparado punto por punto con «Entrega 2 – Reto IMACASA» (2026.11.05)"
---

# 0. Cómo usar este documento

Orden de lectura: este documento → `docs/GUIA_PASO_A_PASO_EQUIPO.md` (los pasos exactos de cada persona, con `INICIAR.bat`, `PROBAR.bat` y `DETENER.bat` para Windows) → el PDF del profesor. Las 200 fotos originales y las máscaras de Kaggle **no** vienen en el paquete (pesan cientos de MB): solo hacen falta para reentrenar y van en `datos_originales/`.

Es el documento que debe leer primero cualquier persona que retome el proyecto. Contiene tres cosas: (1) qué se hizo, (2) qué dice el PDF del profesor y en qué estado está cada exigencia, (3) qué falta y quién puede hacerlo. Si otro documento de `docs/` lo contradice, **manda este** (algunos son anteriores: `MATRIZ_RUBRICA.md`, `PLAN_PUNTOS_RUBRICA.md`, el encabezado de `ESTADO_Y_ALCANCE.md`).

Convención de estados: **Cumplido** = existe y se ejecutó con evidencia · **Parcial** = existe pero falta ejecutarlo o completarlo · **Falta** = no existe todavía · **Reportado** = lo dice el equipo, no se re-ejecutó en esta revisión. No se asignan puntos: no hay base para estimar la nota.

# 1. Resumen en diez líneas

- Estación **PC08**, alcance declarado **modo (a) Pass/Fail**: un veredicto `OK`/`DEFECTO` por pieza, sin cajas. El PDF dice que elegir (a) con análisis honesto vale más que prometer (c) sin sustento.
- Servicio FastAPI en Docker con `/health`, `/info`, `/predict`, autenticación HTTP Basic, contrato del PDF y una interfaz web.
- Pipeline de dos etapas entrenadas: **etapa 1** localiza la hoja (segmentador entrenado, rechaza capturas no inspeccionables); **etapa 2** clasifica OK/DEFECTO con un modelo entrenado con **defectos sintéticos**.
- El detector de anomalías original (2 referencias, umbral 1.2827057838) se conserva como evidencia de apoyo y de la falla PC08_164.
- Lo que **no** existe: métricas sobre defectos reales, túnel público probado, CI ejecutado en GitHub, DVC/MLflow, medición en GPU, esquema de planta dibujado, tabla de datos, plan de 6 meses con presupuesto e informe PDF.
- Riesgo mayor para la presentación: **latencia** en CPU (hasta ~54 s en 2 vCPU; más de 187 s en el Docker de Windows del equipo con la foto DSC00485). Ver §5.

# 2. Qué hicimos (cronología resumida)

| Fase | Qué se hizo | Evidencia / archivo |
|---|---|---|
| Base (v0.1–0.4) | Detector tipo PatchCore con WideResNet50-2 congelada, 2 referencias (PC08_141, PC08_157), umbral p95 = 1.2827057838; API, Docker, Basic Auth, logs, hashes | `models/modelo_v2.pt`, `models/politica_demo.json`, `evidence/` |
| v0.5 | Localización geométrica por color y rechazo `CAPTURE_NOT_INSPECTABLE` (422); UI automática; evidencia de falla de PC08_164 (OK → DEFECTO con brillo ×0.8) | `evidence/v051_PC08_164_brightness_repro.json` |
| Auditoría de fotos | De 200 fotos solo ~25 muestran una hoja utilizable; ~125 son fotogramas de una persona afilando (cámara lenta). Se descartaron 154 como escena | `data/audit/` |
| Etapa 1 (v0.6.0) | Auto-etiquetado con Grounding DINO + SAM en Kaggle (34 máscaras únicas aceptadas), entrenamiento del segmentador, IoU 0.898 en 5 fotos de examen (optimista) | `models/localizador_hoja.pt`, `docs/autoetiquetar_hoja_kaggle.ipynb`, `docs/entrenar_localizador_kaggle.ipynb`, `evidence/localizador_v1_*` |
| Etapa 2 (v0.6.3) | Generador de defectos sintéticos + regresión logística sobre las mismas características de 1536 dim; AUROC por ventana 0.959 y exactitud balanceada 0.95 **solo sobre defectos sintéticos y misma sesión** | `models/clasificador_defectos.pt`, `scripts/synthetic_defects.py`, `scripts/train_defect_head.py`, `docs/entrenar_defectos_sinteticos_kaggle.ipynb` |
| Integración (v0.6.x) | `verdict` sale del clasificador cuando existe su `.pt`; campos extra `verdict_source`, `anomaly_verdict`, `classifier`; `VERDICT_SOURCE=anomaly` restaura lo anterior | `app/vision.py`, `app/defect_head.py`, `app/main.py` |
| UI (v0.6.3–0.6.7) | Diseño simplificado a gusto del equipo: subir foto, resultado y métricas; un solo botón «Inspeccionar automáticamente» sobre la imagen; sin botones de simulación, sin «evidencia de limitaciones», sin «trazabilidad técnica» | `app/static/index.html`, `app/static/ui.js` |
| Cierre (v0.6.7) | Pruebas que se omiten sin pesos (para que el CI funcione sin `.pt`), versiones de acciones de GitHub, guía de entrega, empaquetado | `CHANGELOG.md`, `docs/ENTREGA_A_COMPANEROS.md` |

Pruebas locales: `ruff` limpio; 56 `pytest` pasan con pesos; en una copia sin `.pt` pasan 53 y se omiten 3. Docker en Windows (CPU) arrancó y la interfaz funcionó, **reportado por el equipo**.

# 3. Comparación con el PDF del profesor

## 3.1 Alcance del detector (PDF §II)

| Exigencia | Estado | Notas |
|---|---|---|
| Declarar explícitamente a/b/c y defenderlo según defectos y datos | **Cumplido** | Modo (a). Justificación: no hay defectos confirmados ni anotaciones por región. Texto en `docs/ESTADO_Y_ALCANCE.md` y `docs/PLAN_DATOS_MODO_B.md` |
| Si (b)/(c): implementarlo de verdad | No aplica | Un recuadro alrededor de toda la pieza **no** es modo (b); no se debe presentar así |
| «Análisis honesto» | **Cumplido** | Se documentan fallas y qué no se puede afirmar |

## 3.2 Servicio de inferencia en Docker (PDF §III · rúbrica 20 pts)

| Exigencia | Estado | Notas |
|---|---|---|
| Corre en Docker | **Parcial / Reportado** | `Dockerfile`, `compose.yaml`; arrancó en la máquina del equipo. Falta repetirlo con v0.6.7 en las máquinas de los compañeros |
| `GET /health` sin auth, 200 `{"status":"ok"}` | **Cumplido** | Probado con uvicorn real y curl |
| `GET /info` con auth; equipo, estación, versión, modo, modelo, timestamp | **Cumplido** | Sin auth 401, con auth 200. El JSON trae equipo, estación, versión, modo, modelo y timestamp |
| `POST /predict` con campo `file` multipart | **Cumplido** | |
| Contrato: `verdict`, `confidence`, `mode`, `image_size`, `inference_ms` (y `detections` solo en b/c) | **Cumplido** | En modo (a) no se devuelven `detections`. Hay campos extra (`verdict_source`, `anomaly_*`, `classifier`) que el contrato no prohíbe |
| `verdict` solo `"OK"` o `"DEFECTO"` | **Cumplido** | Una captura no inspeccionable devuelve **HTTP 422**, nunca un tercer valor |
| **Túnel público** y credenciales conocidas con antelación | **Falta** | Nadie ha probado ngrok/Cloudflare. El profesor automatiza las 4 pruebas `curl`: hay que comunicarle la URL antes |
| Prueba en vivo con imagen «de su repo» | **Parcial** | Usar `examples/captura_cruda_DSC00437.jpg` (200 + OK). Cualquier otra foto puede dar 422 |

## 3.3 Demo del modelo de visión (PDF §IV · 15 pts)

| Exigencia | Estado | Notas |
|---|---|---|
| Explicar pipeline preproceso → modelo → postproceso → respuesta | **Parcial** | Está en README y `ESTADO_Y_ALCANCE.md`; falta pasarlo al informe con un diagrama |
| Ejemplo OK real con JSON | **Cumplido** | `examples/captura_cruda_DSC00437.jpg` |
| Ejemplo DEFECTO | **Parcial** | Solo hay uno con defectos **dibujados** (`examples/sintetico_DSC00437_defectos.png`). No hay un defecto real confirmado. Hay que decirlo siempre |
| Imagen con cajas dibujadas (b/c) | No aplica | |
| **Un caso donde el demo falla, explicado** | **Cumplido** | (1) PC08_164 cambia a DEFECTO con brillo ×0.8; (2) el clasificador da OK en la única foto con defecto visible (DSC00462) y DEFECTO en DSC00455; (3) DSC00440 pasa el localizador siendo un fotograma de afilado; (4) 422 en fotos no inspeccionables |
| Honestidad sobre métricas | **Cumplido** | No hay exactitud/AUROC industrial; el AUROC 0.959 es solo sintético y optimista |

## 3.4 Esquema de implementación en planta (PDF §V · 10 pts)

| Exigencia | Estado | Notas |
|---|---|---|
| Elegir y justificar un enfoque | **Parcial** | Hay texto (operador QA, cuna con escala, luz, cámara cenital, nodo edge) en `ARQUITECTURA_Y_OPERACION.md` |
| **Bosquejo propio dibujado** (quién opera, dónde, dispositivo, captura, veredicto, conexión al servicio) | **Falta** | La Figura 1 del PDF es solo referencia: se pide uno propio |

## 3.5 MLOps (PDF §VI · 20 pts)

| Exigencia | Estado | Notas |
|---|---|---|
| CI en cada push: linter + pruebas del contrato + build de Docker | **Parcial** | `.github/workflows/ci.yml` (ruff + pytest en Ubuntu y Windows + docker build). **Nunca se ejecutó en GitHub** |
| Describir cómo se despliega una versión nueva sin tumbar el servicio | **Parcial** | Descrito en `ARQUITECTURA_Y_OPERACION.md` (segundo contenedor, humo, cambio de proxy). El compose actual **no** lo implementa |
| Versionado de datos y modelos: dado un veredicto, decir con qué versión se produjo | **Parcial** | Modelos por SHA-256 + manifiesto, verificados al arrancar; cada respuesta lleva identificadores; datos por hashes/IDs. **No hay DVC ni MLflow** (no afirmarlo) |
| Reentrenamiento: disparador, datos (humano en el bucle, sin fuga), compuerta champion/challenger con rollback, monitoreo | **Parcial** | Política escrita (revisión mensual, 50 piezas etiquetadas por QA, división por máquina/pieza, rollback por release+manifiesto). Falta el umbral numérico de aceptación (no hay criterios de IMACASA) y `scripts/summarize_logs.py` solo describe pruebas locales |
| Distribución de pesos | **Falta** | `*.pt` están en `.gitignore` (≈100 MB cada uno); quien clone no puede correr Docker sin ellos. Usar Release de GitHub y `scripts/fetch_model.py` (ahora descarga los tres modelos y verifica su SHA-256) |

## 3.6 Plan de desarrollo a 6 meses (PDF §VII · 15 pts)

| Exigencia | Estado | Notas |
|---|---|---|
| Hoja de ruta mes a mes con entregables | **Parcial** | Esquema de 6 meses en `ARQUITECTURA_Y_OPERACION.md`; sin entregables medibles por mes |
| Hardware (cámara, iluminación, cómputo edge) con rangos | **Falta** | Hay descripción cualitativa; faltan rangos de precio sustentados |
| Qué necesitan de IMACASA (línea, piezas, datos, tolerancias) | **Parcial** | Lista en `PLAN_DATOS_MODO_B.md` §0 |
| Riesgos y mitigaciones | **Falta** | Sin tabla de riesgos |
| Paso demo → piloto → producción; montaje; refinamiento de CV; infraestructura (edge/cloud) y herramientas MLOps | **Parcial** | Piloto en sombra y puertas de decisión en `PLAN_DATOS_MODO_B.md` §4–5 |

## 3.7 Estimación de datos (PDF §VIII · 10 pts)

| Exigencia | Estado | Notas |
|---|---|---|
| Tabla por defecto (OK, con defecto, split, argumento) | **Falta** | Es la tarea más mecánica del reparto |
| Referencias de literatura (MVTec AD, etc.) | **Falta** | Hay que citarlas (APA/IEEE) |
| Convertir a machetes físicos y dividir por máquina, no por foto | **Parcial** | La regla está escrita; falta la conversión numérica |

Punto de partida real: de 200 fotos solo ~25 sirven; no hay defectos reales confirmados; no hay taxonomía de IMACASA. Sin esos tres acuerdos, las cifras de la tabla deben presentarse como **supuestos a validar**, no como hechos.

## 3.8 Tres estaciones (rúbrica 5 pts)

| Exigencia | Estado | Notas |
|---|---|---|
| Flujo completo que contemple PC08/PC10/PC12 | **Parcial** | Diseño de trazabilidad común en `ARQUITECTURA_Y_OPERACION.md` (`/info` declara PC10/PC12 como «solo diseño»). Falta un diagrama común |

## 3.9 Formato de entrega (PDF §IX · 5 pts)

| Exigencia | Estado | Notas |
|---|---|---|
| PDF ≤ 25 páginas (sin anexos), APA o IEEE | **Falta** | Solo existen documentos técnicos en markdown |
| Repo con servicio, Dockerfile, workflow y cómo correrlo; enlace en la portada | **Parcial** | Contenido listo; falta publicar el repositorio **privado** y poner el enlace |
| Portada con URL del túnel y credenciales | **Falta** | Depende del túnel |
| Servicio activo en la presentación con interfaz | **Parcial** | La interfaz existe; falta el túnel |
| «Vendan el producto a IMACASA» | **Parcial** | `docs/GUION_PRESENTACION.md` existe; ensayarlo |

# 4. Qué falta, en orden de prioridad

| # | Tarea | Por qué | Responsable sugerido |
|---|---|---|---|
| 1 | Docker en otra máquina + túnel público probado desde otra red + las 4 pruebas `curl` + tiempos | Rúbrica API (20). Sin túnel el profesor no puede probar | Compañero 1 |
| 2 | Medir y acotar la **latencia** (ver §5) | Una prueba automatizada puede expirar | Compañero 1 |
| 3 | Repo privado en GitHub, CI ejecutado de verdad, pesos en Release/LFS | Rúbrica MLOps (20) y reproducibilidad | Compañero 2 |
| 4 | Versionado de datos/modelos real mínimo (DVC o registro) y compuerta champion/challenger con umbral escrito | MLOps; hoy solo hashes y política | Compañero 2 |
| 5 | Tabla de estimación de datos por defecto + bibliografía | 10 pts, trabajo de escritorio | Compañero 3 |
| 6 | Esquema de planta dibujado + diagrama de 3 estaciones | 10 + 5 pts | Compañero 3 |
| 7 | Plan de 6 meses: entregables por mes, rangos de hardware, riesgos | 15 pts | Compañero 3 |
| 8 | Informe PDF ≤ 25 págs. con portada (repo, túnel, credenciales) | 5 pts y todo lo demás depende de él | Todos |
| 9 | Ensayo de la presentación con el guion | | Todos |
| Opcional | Benchmark en GPU (`scripts/benchmark_engine.py`, `docs/GUIA_GPU_KAGGLE_T4.md`); imagen Docker con GPU sin probar | Latencia | Quien tenga acceso |
| Opcional | Reducir los PNG `examples/auto_PC08_*.png` a una subcarpeta; suavizar el texto «fondo mate uniforme» de la guía de captura de la UI | Orden | Cualquiera |

# 5. Riesgos para la presentación

1. **Latencia.** La inferencia procesa todas las ventanas de 48×48 de la hoja en CPU. Medido: 2.5–54 s en 2 vCPU según el tamaño de la hoja; en el Docker de Windows del equipo, DSC00485 superó 187 s. El profesor automatiza las pruebas: conviene (a) medir en la máquina que hará de servidor, (b) avisar del tiempo esperado, (c) usar fotos de hoja pequeña para la prueba en vivo y (d) si hace falta, limitar ventanas o usar GPU. **Cambiar el número de ventanas altera las puntuaciones y obliga a recalibrar**; no cambiar el umbral para forzar resultados.
2. **422 en el `/predict` del profesor.** Si usa una foto que el localizador rechaza, recibirá 422. Comunicarle qué imagen usar y mostrar el 422 como caso de fallo declarado.
3. **Pesos fuera del repositorio.** Si el profesor clona el repositorio y no hay pesos, no corre.
4. **`.env`.** Contiene la contraseña; no está incluido en el zip ni debe subirse. Crear uno desde `.env.example` con `API_PASSWORD` no vacío.
5. **Fotos de IMACASA.** El repositorio debe ser privado.

# 6. Qué NO se puede afirmar (puede costar nota)

- Exactitud, AUROC, precisión, recall o sensibilidad industrial: no existen.
- Que un `DEFECTO` sea un defecto físico confirmado; que el contorno azul sea una caja de defecto; que haya modo (b) o (c).
- Que el clasificador detecte defectos reales: se entrenó con defectos dibujados y falló en la única foto real con defecto visible.
- Que la segmentación esté validada: IoU 0.898 es optimista (5 fotos, máscaras automáticas, época elegida con esas fotos).
- Que existan DVC, MLflow, túnel público, CI remoto ejecutado, benchmark en GPU o imagen GPU probada.
- Que el umbral 1.2827057838 esté calibrado: salió de controles cruzados de 2 referencias.
- La promesa de «menos de 35 ms» del Checkpoint 1.

# 7. Cómo retomar el trabajo

**Correr el servicio** (carpeta `demo`, Docker Desktop abierto): copiar `.env.example` a `.env`, escribir `API_PASSWORD=` (el usuario por defecto es `API_USER=equipo_pc08`) y ejecutar `docker compose up --build`. Abrir `http://localhost:8000`. Si el puerto 8000 está ocupado, `docker ps` y detener el contenedor viejo.

**Probar:**

```
curl -i http://localhost:8000/health
curl -i -u USUARIO http://localhost:8000/info
curl -i -u USUARIO -F "file=@examples/captura_cruda_DSC00437.jpg" http://localhost:8000/predict
curl -i -u USUARIO -F "file=@examples/captura_cruda_rechazada_DSC00500.jpg" http://localhost:8000/predict
```

**Pruebas y linter** (sin Docker): `pip install -r requirements-dev.txt`, `ruff check .` y `pytest -q`. Con pesos pasan 56; sin `.pt` se omiten 3.

**Verificar instalación y pesos:** `python scripts/doctor.py` (comprueba sumas SHA-256 de los tres modelos).

**Reentrenar (Kaggle, T4):** los tres cuadernos están en `docs/`: auto-etiquetado → localizador → defectos sintéticos. Las fotos originales (200 `DSC*.jpg`) **no** van en el zip; están en el dataset de Kaggle `inmycasa` del equipo. Las fotos de la cámara son de resolución completa: el entrenamiento las reduce a 1600 px de lado largo y la API rechaza más de 4096 px por lado, 16 MP o 12 MB. Las puntuaciones dependen de esa escala.

**Subir a GitHub:** `docs/ENTREGA_A_COMPANEROS.md` (sección «Subir a GitHub») o, sin instalar Git, la subida web por tandas. El zip incluye los `.pt` porque es para traspaso interno; **no los suban al repositorio con `git add`** (`.gitignore` ya los excluye).

# 8. Mapa de archivos

| Archivo | Para qué sirve |
|---|---|
| `docs/RELEVO_ESTADO_VS_RUBRICA.md` | Este documento |
| `docs/GUIA_PASO_A_PASO_EQUIPO.md` | Pasos exactos por persona: Docker, túnel, GitHub, Release, informe |
| `INICIAR.bat`, `PROBAR.bat`, `DETENER.bat` | Arranque, pruebas del contrato y apagado en Windows (creados sin poder probarlos en Windows) |
| `datos_originales/` | Lugar para las 200 fotos y máscaras (no incluidas) |
| `docs/ENTREGA_A_COMPANEROS.md` | Reparto de trabajo, pruebas, pasos de GitHub |
| `docs/ESTADO_Y_ALCANCE.md` | Detalle técnico, resultados y fallas de las etapas 1 y 2 (su encabezado es de v0.6.0) |
| `docs/ARQUITECTURA_Y_OPERACION.md` | Arquitectura, versionado, reentrenamiento y hoja de ruta base |
| `docs/PLAN_DATOS_MODO_B.md` | Ruta hacia el modo (b) y puertas de decisión |
| `docs/GUION_PRESENTACION.md` | Guion de la exposición |
| `docs/GUIA_GPU_KAGGLE_T4.md` | Medición en GPU |
| `docs/*.ipynb` | Los tres cuadernos de Kaggle |
| `Entrega_2___Reto_IMACASA-1.pdf` | Enunciado del profesor (copia en la raíz del zip) |
| `models/` | `modelo_v2.pt`, `localizador_hoja.pt`, `clasificador_defectos.pt` y sus manifiestos |
| `evidence/` | Resultados ejecutados y capturas de pantalla |
| `examples/` | Fotos para las pruebas y casos del informe, con su procedencia |
