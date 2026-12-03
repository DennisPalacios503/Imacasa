# Plan para evolucionar de modo A a modo B (propuesta, sin datos aún)

**Modo B** = localizar cada región defectuosa con una caja. Hoy es **no viable**: no hay defectos confirmados ni anotaciones por región, y una caja o contorno de la pieza completa no cumple el requisito. Este plan no contiene cantidades inventadas: las cifras se fijan con QA y se justifican por tipo de defecto.

## 0. Acuerdos con IMACASA/QA (bloqueantes)
Taxonomía de defectos (nombre, definición visual, ejemplo), tolerancias y qué se rechaza; caras/zonas de la hoja a inspeccionar; cámara, iluminación y distancia disponibles; velocidad y volumen reales. Sin esto no hay etiqueta, y sin etiqueta no hay modo B ni métrica.

## 1. Protocolo de captura (antes de recolectar)
Cámara cenital fija, luz constante y fondo mate contrastante (lo que ya exige el localizador). Fijar resolución y distancia para que el **defecto mínimo relevante** ocupe un número suficiente de píxeles frente a la ventana de 48 px; esa relación se mide, no se supone. Registrar por toma: `piece_id`, cara/vista, `session_id`, lote, máquina, fecha, parámetros de cámara. Una pieza por toma; varias vistas por pieza.

## 2. Conjuntos
- **Normales confirmados por QA** (para el banco de referencia y para la prueba).
- **Defectuosos confirmados** por tipo, con **caja por región** dibujada por QA; idealmente dos revisores y registro de desacuerdos.
- **Separación por pieza física, sesión y, si existe, máquina** (nunca fotos de una misma pieza en particiones distintas). Si solo hay una máquina, declararlo.
- **Prueba sellada**: no se usa para elegir umbral ni arquitectura; acceso controlado y renovación periódica.

## 3. Evaluación (solo con la prueba sellada)
Por tipo de defecto: recall con intervalo de confianza; tasa de falso rechazo; para modo B, calidad de localización (IoU/solape con las cajas de QA). Criterios de aceptación acordados **antes** de ver resultados y ligados al coste industrial. Medir también robustez: variaciones de brillo (como la de PC08_164), posición y reflejos.

## 4. Camino técnico
Etapa 1: repetir el modelo no paramétrico con bancos de normales confirmados y umbral calibrado en validación. Etapa 2: mapa de anomalía por ventana → regiones candidatas → comparación con cajas de QA. Etapa 3 (solo si hay suficientes defectos confirmados): detector supervisado. Cada paso es una **versión nueva** (artefacto + manifiesto + hash), con piloto en sombra sin rechazo automático antes de operar.

## 5. Puertas de decisión
No pasar de etapa sin: taxonomía firmada → protocolo de captura probado → conjuntos separados → criterios acordados → resultado en prueba sellada. Si falla una, se documenta y se repite; no se relaja el criterio.
