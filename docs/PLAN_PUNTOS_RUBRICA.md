> **Nota 2026-12-02:** documento anterior a v0.6.7. El estado vigente y la comparación con la rúbrica están en `docs/RELEVO_ESTADO_VS_RUBRICA.md`.

# Plan contra la rúbrica del profesor (Entrega 2, 100 pts) — se actualiza en cada paso

Fuente: `Entrega_2___Reto_IMACASA-1.pdf`. Estado real a 2026-12-01; nada se cuenta como logrado sin evidencia.

## Decisión del equipo (2026-12-01): defectos sintéticos
Se entrenará un detector de defectos con **defectos sintéticos** para demostrar el mecanismo (modo b o c) porque no existen defectos confirmados. Reglas que se mantienen:
1. Siempre se dice, en pantalla, informe y presentación: *"entrenado con defectos sintéticos; demuestra el mecanismo, no mide desempeño sobre defectos reales de IMACASA"*.
2. Las clases de defecto sintético son **ilustrativas del equipo**, no una taxonomía de IMACASA.
3. Las métricas, si se reportan, se rotulan "sobre defectos sintéticos" y no se presentan como desempeño industrial.
4. Un `DEFECTO` predicho sigue sin ser un defecto físico confirmado. PC08_164 y su falla ante el brillo se conservan.
5. El enunciado dice que (b)/(c) tienen mayor mérito *"siempre que el demo realmente los implemente y la justificación sea sólida"*: la justificación es la honestidad anterior, no el desempeño.

## Dos etapas
1. **Localizador de la hoja** (segmentador binario, `scripts/train_localizer.py`, entrenado en Kaggle con máscaras propias). Sin etiquetas de defecto.
2. **Detector de defectos** entrenado con defectos sintéticos sobre la superficie localizada, con caja (y clase ilustrativa si se elige modo c).

## Mapa rúbrica → estado → siguiente paso
| Componente (pts) | Qué pide el enunciado | Estado hoy | Siguiente paso |
|---|---|---|---|
| API en Docker (20) | `/health` 200, `/info` 401/200, `/predict` con `file`; contrato correcto; auth; túnel | Funciona local en Docker; túnel **sin probar** | Probar ngrok/Cloudflare desde otra máquina. **Riesgo:** el profesor probará con fotos de IMACASA; hoy dan 422 hasta tener la etapa 1. Si se pasa a modo b/c, `/predict` debe devolver `detections` con `bbox` |
| Demo de visión (15) | Pipeline claro; alcance a/b/c declarado y justificado; ejemplos honestos **incluida una falla**; en b/c, imagen con cajas dibujadas | Modo A con falla documentada (PC08_164) | Etapa 1 → etapa 2 sintética → devolver cajas y dibujarlas en la UI; declarar modo y justificarlo |
| MLOps (20) | CI/CD real con linter, pruebas y build; versionado de **datos y modelos** (DVC/MLflow) que permita decir con qué versión se produjo un veredicto; política de reentrenamiento con compuerta y monitoreo | Hashes, logs, CI **escrito pero no ejecutado**, políticas documentadas; sin DVC/MLflow | Publicar y correr CI; implementar versionado real mínimo (p. ej. DVC para datos y registro de modelos) y la compuerta champion/challenger con rollback |
| Plan 6 meses (15) | Fases mes a mes, hardware con rangos, necesidades de IMACASA, riesgos, paso a piloto, montaje | Hoja de ruta base en `ARQUITECTURA_Y_OPERACION.md` | Completar presupuesto y riesgos en el informe |
| Esquema en planta (10) | Bosquejo propio: quién opera, dónde, dispositivo, captura, veredicto, conexión | Solo texto | Dibujar el esquema (cabina, cámara cenital, luz, cuna con escala, nodo edge, monitor) |
| Datos para producción (10) | Tabla **por defecto**: OK, con defecto, split, argumento; convertir a machetes físicos; dividir por **máquina física** | No entregada | Completar con `PLAN_DATOS_MODO_B.md`, referencias tipo MVTec y la variabilidad de cada defecto |
| Tres estaciones (5) | Flujo que contemple PC08/PC10/PC12 | Diseño en `ARQUITECTURA_Y_OPERACION.md` | Incluir diagrama común en el informe |
| Reporte y repo (5) | PDF ≤25 págs., APA/IEEE, repo con servicio, Dockerfile, workflow y cómo correrlo | Repo casi listo | Redactar PDF; portada con URL del repo, túnel y credenciales |

## Orden de trabajo propuesto
1. Etapa 1 (kit de etiquetado → Kaggle → `localizador_hoja.pt`). 2. Integrar localizador con rechazos y repetir la prueba de las 200 fotos. 3. Generador de defectos sintéticos con cajas + entrenamiento etapa 2. 4. Decidir modo a/b/c con evidencia y adaptar `/predict`, UI y pruebas. 5. CI real + túnel + versionado DVC/MLflow. 6. Informe, tabla de datos y esquema de planta.
