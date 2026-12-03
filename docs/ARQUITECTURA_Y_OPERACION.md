# Alcance de la base nueva

Esta base implementa PC08 en modo A. PC10 y PC12 son estaciones de futura integración, no modelos simulados. La interfaz no ofrece resultados de estaciones inexistentes.

## Flujo actual

Operador → cámara/captura superior → navegador de estación → localización automática → HTTPS/túnel → API autenticada → decodificación → ventanas → extractor congelado → banco de referencia → p95 → regla provisional → JSON e interfaz.

Los logs registran ID de solicitud, hora UTC, hash de imagen, versiones de datos/modelo, hash de pesos, puntuación, umbral, cobertura, latencia y veredicto. No registran contraseñas ni imágenes. Rotación: 5 MB por archivo y tres respaldos. La imagen se procesa en memoria. El contenedor opera como usuario sin privilegios y solo publica el puerto sobre loopback; el túnel conecta al puerto local.

La localización automática usa fondo uniforme y geometría; no verifica identidad semántica. La interfaz v0.5 rechaza fotos complejas y no expone selección manual al operador; la API técnica conserva región manual solo para depuración. Para planta se propone una cuna de posicionamiento con cámara fija y luz controlada, a validar con QA; no se afirma que una cámara cenital mida torsión.

## Integración de tres estaciones

Un futuro coordinador asociará `piece_id`, `station_id`, `capture_id`, `model_version` y `data_version`. Cada estación tendrá su propio servicio/modelo y contrato equivalente. Un catálogo indicará capacidades y estado; solo enrutar hacia estaciones disponibles. Agregar almacenamiento de imágenes autorizado y registros persistentes para QA. PC08 no debe decidir por PC10/PC12 ni reutilizar umbrales entre ellas.

## Qué está implementado

- Inferencia real del checkpoint v2 y regla trazable; entrada por archivo sin dependencia del nombre.
- API con Basic Auth, validación básica de entradas, serialización de inferencia y logs rotativos.
- Interfaz v0.5 con localización automática controlada, rechazo explícito y trazabilidad técnica.
- Rechazo explícito de capturas incompatibles antes de ejecutar el detector de anomalías.
- Pruebas locales y workflow de CI preparado.
- Reconstrucción real del banco y estudio de un candidato; no promoción automática.
- Resumen de logs ejecutable con tasas predichas, márgenes, cobertura y latencia. Es monitoreo descriptivo, no diagnóstico validado de drift.

## Qué es propuesta, no resultado

- DVC/registro de modelos, monitorización central, despliegue sin interrupción y aprendizaje periódico.
- Validación industrial, verificación de tolerancias y dataset de prueba independiente.
- Integración efectiva con las otras dos estaciones y hardware físico.
- Aprobación del conjunto de defectos por calidad. No basta un veredicto del algoritmo para crear una etiqueta verdadera.

## Versionado mínimo

Conservar código por commit y release; modelos por hash SHA-256 y manifiesto; selección de datos por hashes, IDs y condición provisional. Cada respuesta lleva ambos identificadores. Para un nuevo modelo, guardar otro archivo y otro manifiesto: nunca sobrescribir el actual sin poder volver atrás. Los pesos originales del experimento se preservan.

## Política de reentrenamiento propuesta

Revisar mensualmente o ante cambios de cámara, luz, pieza o proceso. Como disparador operativo inicial propuesto, revisar al acumular 50 piezas nuevas etiquetadas por QA; esta cifra es una política de trabajo, no garantía estadística. Cambios persistentes de puntuación o cobertura requieren investigar captura antes de reentrenar.

QA debe confirmar etiquetas y ubicación cuando corresponda. Registrar pieza física, máquina, lote, sesión y varias vistas. Dividir por máquina física cuando sea posible, como solicita el enunciado, y por pieza/sesión para evitar fuga. Si solo hay una máquina, declarar la limitación. No separar fotos de una misma pieza entre particiones. No entrenar automáticamente con predicciones del propio sistema.

Comparar un modelo candidato contra el vigente en validación y en una prueba reservada confirmada por QA. Antes de ejecutar, acordar límites de omisiones, falsos rechazos y latencia según el coste industrial; hoy no existen criterios confirmados, por lo que no inventamos un umbral de aceptación industrial. Usar un conjunto fijo para comparabilidad, controlar acceso y renovarlo periódicamente para evitar sobreajuste por decisiones repetidas. No promover si falta evidencia.

Despliegue futuro: iniciar candidato en segundo contenedor/puerto, verificar salud y prueba de humo, cambiar proxy, conservar el contenedor anterior y revertir ante errores. El compose actual es de un solo servicio y no implementa conmutación sin interrupción. Rollback mínimo: recuperar el release de código y el checkpoint/manifiesto anteriores juntos y reiniciar.

## Hoja de ruta propuesta

1. Mes 1: acordar defectos y tolerancias con QA, inventario de máquinas, protocolo de captura y trazabilidad.
2. Mes 2: ensayar luz/soporte/cámara con piezas etiquetadas; medir resolución real para defectos relevantes.
3. Mes 3: dataset depurado por grupos, modelo candidato y protocolo de evaluación acordado.
4. Mes 4: piloto en sombra, sin rechazo automático; medir omisiones y falsos avisos con QA.
5. Mes 5: registro de modelos, monitorización y procedimiento de actualización/rollback probado.
6. Mes 6: evaluación de aceptación y operación supervisada; producción solo si pasa criterios. Integración gradual PC10/PC12.

Este documento es base técnica, no reemplaza todavía el reporte final de hasta 25 páginas: faltan presupuesto documentado, cifras de captura argumentadas por defecto, esquema gráfico propio, bibliografía y portada con URL real. No se ha comprado hardware ni publicado el servicio.
