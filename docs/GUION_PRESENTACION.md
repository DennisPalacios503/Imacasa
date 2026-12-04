# Guion de demostración (≈6 min) — v0.6.7

Antes de empezar: `INICIAR.bat` ejecutado, túnel abierto, URL y credenciales ya entregadas al profesor, y **una prueba previa con la foto que se va a usar** (la primera inferencia carga el modelo y tarda más).

## Secuencia
1. **Contexto (30 s).** Estación PC08, alcance **modo (a) Pass/Fail**: un veredicto por pieza, sin cajas. Se eligió (a) porque no hay defectos confirmados ni anotaciones por región; el enunciado dice que (a) con análisis honesto vale más que prometer (c) sin sustento. Hoy no hay cámara ni línea conectadas.
2. **Contrato (1 min).** Desde otra computadora vía túnel (solo si ya se probó): `/health` 200, `/info` sin credenciales 401, con credenciales 200, `/predict` con `file` 200.
3. **Flujo del operador (2 min).** En la interfaz: mostrar la guía de captura → subir `captura_cruda_DSC00437.jpg` → **Inspeccionar automáticamente** → `OK`; el contorno azul es la hoja localizada, no una caja de defecto. Luego `sintetico_DSC00437_defectos.png` → `DEFECTO` (**decir que los defectos están dibujados**). Luego `captura_cruda_rechazada_DSC00500.jpg` → **Repetir captura** (422): el sistema prefiere no opinar a inventar un veredicto.
4. **Pipeline (1 min).** Foto → etapa 1 (segmentador entrenado que localiza la hoja y rechaza lo no inspeccionable) → ventanas de 48×48 → características WideResNet50-2 → etapa 2 (clasificador entrenado con defectos sintéticos) → `verdict` + `confidence`. El detector de anomalías contra 2 referencias queda como apoyo.
5. **Honestidad técnica (1 min).** Casos donde falla: no detecta la única foto real con defecto visible (DSC00462); marca DEFECTO en DSC00455; PC08_164 cambia a DEFECTO con brillo ×0.8 en el detector de anomalías. Es un demo del mecanismo, no una medida de calidad.
6. **MLOps y siguiente paso.** Hashes de modelos y respuesta trazable, CI (solo si ya corrió), política de reentrenamiento con compuerta champion/challenger, y el plan hacia el modo (b) en `docs/PLAN_DATOS_MODO_B.md`.

## Se puede decir
- "Demo de dos etapas entrenadas: localizador de hoja y clasificador con defectos sintéticos."
- "DEFECTO es una señal para revisión humana, no un defecto confirmado."
- "Los puntajes y el umbral exactos, con su contexto."

## No se dice
Accuracy/AUROC/recall/sensibilidad industrial · "detecta defectos reales" · "defecto confirmado" · "modo B/C" · "validado en planta" · que el contorno azul es una caja de defecto · que DVC, MLflow, túnel, CI remoto o GPU funcionan si no se ejecutaron · tiempos sin hardware ni repeticiones; que el clasificador se midió en GPU (solo se midió el detector de apoyo).

## Preguntas difíciles
- *¿Por qué usaron defectos sintéticos?* Porque no hay defectos reales confirmados; sirven para demostrar el mecanismo, y así se declara. No miden desempeño real.
- *¿Por qué falla en la foto con defecto real?* El clasificador solo vio defectos dibujados, de una sola sesión de fotos; es el límite esperado con tan pocos datos.
- *¿Por qué no cambian el umbral?* Se fijó con datos de validación y moverlo para acomodar casos sería ajustar a lo observado, sin datos independientes.
- *¿Y la precisión?* No se puede medir: no hay etiquetas confiables ni prueba independiente. El plan de datos (tabla) dice cuánto hace falta.
- *¿Por qué tarda?* En CPU revisa todas las ventanas de la hoja. En una GPU T4 medimos 3.0 s (hoja estándar) y 5.9 s (hoja grande, 597 ventanas), contra 9.0 s y 68.4 s en CPU; esa medición usó el detector de apoyo, no el clasificador (`evidence/benchmark_pipeline_*.json`).
- *¿Funciona en planta?* No probado: es una propuesta de estación con cámara cenital, luz controlada y cuna con escala.
