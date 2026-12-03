> **Nota 2026-12-02:** documento anterior a v0.6.7. El estado vigente y la comparación con la rúbrica están en `docs/RELEVO_ESTADO_VS_RUBRICA.md`.

# Matriz de cumplimiento — sin estimación inventada de nota

La referencia es `Entrega_2___Reto_IMACASA-1.pdf`, cinco páginas, compartido por el usuario. El modo A está permitido expresamente. No se atribuyen puntos automáticamente a una funcionalidad por existir.

| Componente | Puntos | Evidencia disponible | Pendiente para cerrar |
|---|---:|---|---|
| API en Docker | 20 | `/health`, `/info`, `/predict`, Basic Auth, inferencia real, contrato probado; Dockerfile y Compose CPU/GPU | Ejecutar contenedor y probar túnel desde otra computadora. |
| Demo de visión | 15 | Pipeline con localización automática controlada y rechazo de capturas, modo A, ajuste reproducible desde fotos, dos referencias, inferencia real, evidencia por ventanas y falla; modelo versionado | No hay defecto industrial confirmado; no presentar una predicción como verdad. Validar encuadre y mostrar limitaciones. |
| MLOps | 20 | 40 pruebas locales (34 de v0.4 + 6 de v0.5.1, ejecutadas el 2026-12-01), workflow linter/pruebas/build, hashes, logs, ajuste y evaluación ejecutados; política de reentrenamiento y rollback documentados | Publicar repo y comprobar CI real; desplegar un candidato y ensayar rollback. No afirmar que hay MLflow/DVC instalados. |
| Plan seis meses | 15 | Fases, necesidades y cómputo documentados | Completar presupuesto con rangos sustentados y riesgos; revisar cifras con el equipo. |
| Implementación en planta | 10 | Propuesta escrita de operador QA, cuna, luz, cámara y servicio | Dibujar esquema propio de planta y ubicación de equipos; propuesta sin montaje físico. |
| Datos de producción | 10 | Política de split por máquina/pieza y prevención de fuga | Completar tabla de cantidades estimadas por defecto y vistas, con bibliografía; hoy no está entregada. |
| Tres estaciones | 5 | Arquitectura PC08/PC10/PC12 y trazabilidad común | PC10 y PC12 son diseño, sin modelos operativos. |
| Reporte/repositorio | 5 | Código, README, pruebas y guía de colaboración | Redactar PDF de hasta 25 páginas, bibliografía, URL repo, túnel y credenciales privadas; comprobar CI y portada final. |

## Criterios de salida para la presentación

1. El servicio arranca en Docker con el checkpoint correcto y credenciales no vacías.
2. Los cuatro comandos del enunciado responden 200/401/200/200 desde otra computadora.
3. La interfaz muestra una inferencia nueva; no una respuesta precalculada ni dependiente del nombre del archivo.
4. Se presentan las limitaciones de PC08_164 y el efecto del brillo. No se declara modo B.
5. Se registra hardware y latencia medida. No se mantiene la promesa de menos de 35 ms del Checkpoint.
6. Se reemplaza la cifra no auditada de 68 imágenes / 50–50 por la auditoría real de 200 fotos.
7. Repo, workflow y documentación corresponden a la misma versión del modelo.
8. El PDF final no supera 25 páginas sin anexos y la portada contiene los datos reales de acceso.

No hay base para garantizar máxima nota ni afirmar que el modelo ya cumple calidad industrial. La estrategia es demostrar ingeniería funcional y documentar rigurosamente las limitaciones, como permite el enunciado.
