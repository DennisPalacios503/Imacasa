# Guía paso a paso para el equipo PC08 (sin preguntar nada)

Léanla junto con `docs/RELEVO_ESTADO_VS_RUBRICA.md` (qué falta) y el PDF del profesor (en la raíz del paquete). Cada persona hace su bloque; los tres comparten el informe.

## 0. Arrancar el proyecto en cualquier computadora con Windows (5 minutos)
1. Instalar **Docker Desktop** (docker.com), abrirlo y esperar a que diga *running*.
2. Descomprimir el paquete. Entrar a la carpeta `demo`.
3. Doble clic en **`INICIAR.bat`**. La primera vez construye la imagen (varios minutos) y crea `.env` con usuario `equipo_pc08` y una clave nueva que se muestra en pantalla: **anótenla**; es la que va en la portada del informe. Se abre http://localhost:8000.
4. Doble clic en **`PROBAR.bat`**: ejecuta las pruebas del contrato y muestra tiempos. Esperado: `/health` 200; `/info` 401 sin clave y 200 con clave; `/predict` 200 (OK), 200 (DEFECTO sintético) y 422 (captura rechazada).
5. **`DETENER.bat`** apaga el servicio.
Si falla: `docker compose logs --tail 50` y busquen el mensaje. Puerto 8000 ocupado: `DETENER.bat` o `docker ps` y detener el contenedor viejo. (Los `.bat` no se pudieron probar en Windows al prepararlos: si fallan, los comandos manuales están en `README.md`.)

---
## BLOQUE 1 · Docker y túnel público (rúbrica API, 20 pts)
**Entregable:** URL pública estable, credenciales, las 4 pruebas `curl` verificadas desde **otra red** (por ejemplo datos del celular) y tiempos medidos.

1. Hacer el punto 0 en la computadora que servirá durante la presentación. Debe estar enchufada, sin suspensión y con Docker abierto.
2. **Túnel con ngrok** (recomendado porque puede dar una URL fija): crear cuenta en ngrok.com, instalar, ejecutar `ngrok config add-authtoken SU_TOKEN` y luego `ngrok http 8000`. Copiar la URL `https://...`. Revisar en su panel de ngrok si ofrece un dominio fijo gratuito y usarlo (no pude verificar las condiciones actuales del plan gratuito).
   **Alternativa Cloudflare:** `cloudflared tunnel --url http://localhost:8000` (sin cuenta, pero la URL cambia en cada ejecución: hay que avisarle al profesor la nueva URL).
3. Probar desde otra red: `PROBAR.bat https://SU-URL` (o los `curl` del PDF). Si ngrok devuelve una página HTML de aviso, añadir a `curl` la cabecera `-H "ngrok-skip-browser-warning: 1"`.
4. **Medir el tiempo** de `/predict` con `captura_cruda_DSC00437.jpg`. Si pasa de ~60 s, el profesor puede ver un tiempo de espera agotado: avisarle del tiempo esperado, elegir fotos de hoja pequeña para la prueba en vivo y ver `docs/RELEVO_ESTADO_VS_RUBRICA.md` §5. No cambiar el umbral ni el número de ventanas sin recalibrar.
5. Enviar al profesor, **antes** de la presentación: URL, usuario, clave y la imagen que debe usar (`examples/captura_cruda_DSC00437.jpg`).
6. Dejar escrito en el informe: equipo usado (CPU/RAM), tiempos medidos y fecha de la prueba.

---
## BLOQUE 2 · GitHub, CI y MLOps (rúbrica MLOps, 20 pts)
**Entregable:** repositorio **privado** con CI ejecutado en verde (o el rojo explicado), pesos descargables, versionado y política de reentrenamiento.

1. Instalar **Git** (git-scm.com/download/win; opciones por defecto), cerrar y reabrir PowerShell, comprobar `git --version`, y configurar una vez: `git config --global user.name "Nombre"` y `git config --global user.email "correo_de_github"`.
2. En github.com: **New repository**, **Private**, sin README ni `.gitignore`.
3. En PowerShell, dentro de `demo`:
```
git init -b main
git add .
git status
```
   Verificar que **no** aparecen `.env`, archivos `.pt` ni `datos_originales/` (salvo su `LEEME.txt`).
```
git commit -m "PC08 v0.6.7"
git remote add origin https://github.com/USUARIO/REPO.git
git push -u origin main
```
4. Pestaña **Actions**: debe correr `CI` (ruff + pytest en Ubuntu y Windows + build de Docker). Abrir el resultado. Si falla, copiar el error: lo más probable es la versión de alguna acción (`actions/checkout@v6`, `setup-python@v5`, `upload-artifact@v4`) o la instalación de dependencias; se corrige en `.github/workflows/ci.yml`. **Anotar el resultado real** en el informe, sea verde o rojo.
5. **Pesos como Release:** en el repositorio → *Releases* → *Draft a new release* → etiqueta `model-v0.6.7` → adjuntar los tres archivos de `models/` (`modelo_v2.pt`, `localizador_hoja.pt`, `clasificador_defectos.pt`) → *Publish*. Quien clone puede traerlos con `python scripts/fetch_model.py --repo USUARIO/REPO` (usa GitHub CLI `gh`; verifica SHA-256). Escribir esa instrucción en el README y en la portada del informe.
6. **Colaboradores:** *Settings → Collaborators*: invitar al equipo y al profesor (privado, con fotos de IMACASA).
7. **Versionado (mínimo defendible):** cada respuesta de `/predict` y `/info` ya incluye hash del modelo y versiones de modelo/datos; los modelos tienen manifiesto con SHA-256; el release de código se etiqueta (`git tag v0.6.7 && git push --tags`). Si les alcanza el tiempo, añadan DVC (`pip install dvc`, `dvc init`, `dvc add data/...`) **y entonces sí** pueden decir que usan DVC; si no, escriban que es propuesta.
8. **Reentrenamiento:** ya está la política en `docs/ARQUITECTURA_Y_OPERACION.md`. Tarea: pasarla al informe con las cuatro partes del PDF (disparador, datos sin fuga, compuerta champion/challenger con rollback, monitoreo) y fijar un umbral de aceptación **como propuesta** (por ejemplo, "el candidato no sube la tasa de falsos rechazos y mejora el recall de defectos confirmados en un conjunto fijo") sin inventar cifras de desempeño.
9. **Despliegue sin tumbar el servicio:** describir el procedimiento de `ARQUITECTURA_Y_OPERACION.md` (candidato en segundo contenedor/puerto, prueba de humo, cambio de proxy, rollback). El compose actual no lo implementa: decirlo.

---
## BLOQUE 3 · Plan, planta, datos y 3 estaciones (15 + 10 + 10 + 5 pts)
**Entregable:** secciones del informe y dos figuras.

**A. Plan a 6 meses (15).** Una tabla Mes | Fase | Entregables | Responsable. Base en `ARQUITECTURA_Y_OPERACION.md` (mes 1 acuerdos con QA y tolerancias; 2 ensayo de luz/cámara; 3 dataset y modelo candidato; 4 piloto en sombra; 5 registro de modelos y rollback; 6 evaluación de aceptación). Añadir: hardware con **rangos de precio buscados por ustedes y citados** (cámara industrial global shutter, iluminación difusa y rasante, nodo edge con GPU o mini-PC, cabina); qué se necesita de IMACASA (acceso a línea, piezas, QA que etiquete, tolerancias); **tabla de riesgos y mitigaciones**; paso demo → piloto → producción; infraestructura (edge vs cloud) y herramientas MLOps.

**B. Esquema de planta (10).** Dibujar **uno propio** (PowerPoint, draw.io, papel escaneado): quién opera (QA), dónde (final de línea), dispositivo (cabina con cámara cenital), cómo se captura (cuna con tope y regla de escala, luz constante), cómo se muestra el veredicto (monitor con OK/DEFECTO) y cómo se conecta con el servicio (nodo edge con Docker `/predict`). Es **propuesta**, sin montaje físico. No copiar la Figura 1 del PDF.

**C. Tabla de datos (10).** Plantilla (una fila por defecto de PC08). Las cifras son **supuestos a validar con QA**; justifíquenlas con la literatura (tipo MVTec AD: cientos de imágenes OK por categoría; supervisado: miles de instancias por clase) y con variabilidad, tamaño y desbalance.

| Defecto (a acordar con QA) | OK | Con defecto | Split (por máquina física) | Argumento | Machetes físicos a capturar |
|---|---|---|---|---|---|
| (ej.) Óxido | ... | ... | 70/15/15 | alta variabilidad de tono y forma | ... |
| (ej.) Mal desbarbado | ... | ... | 70/15/15 | defecto pequeño en el borde | ... |
| (ej.) Golpe / deformación | ... | ... | 70/15/15 | ... | ... |

Convertir imágenes a machetes: machetes = imágenes ÷ vistas por machete (ver `PLAN_DATOS_MODO_B.md` §1). Dividir **por máquina física, no por foto**. Dato real de partida a declarar: de 200 fotos solo ~25 sirven y no hay defectos reales confirmados.

**D. Tres estaciones (5).** Un diagrama: PC08, PC10 y PC12 con su cámara y nodo, un servicio `/predict` por estación (mismo contrato, `/info` indica estación), trazabilidad común (pieza, estación, versión de modelo) y un tablero central de monitoreo. Hoy solo PC08 funciona; PC10 y PC12 son diseño.

---
## TODOS · Informe PDF (máximo 25 páginas sin anexos; APA o IEEE)
Esquema sugerido (páginas aproximadas):
1. **Portada**: título, equipo y estación PC08, **URL del repositorio, URL del túnel, usuario y clave**, versión 0.6.7, fecha (1).
2. Resumen y alcance elegido: **modo (a)** y justificación (1–2).
3. Pipeline y demo: etapas 1 y 2, JSON de ejemplo OK y DEFECTO sintético, **caso donde falla** (de `docs/ESTADO_Y_ALCANCE.md`), capturas de pantalla de la UI (3–4).
4. API y despliegue (Docker, endpoints, contrato, auth, túnel, tiempos medidos) (2).
5. MLOps: CI, versionado, reentrenamiento, monitoreo, despliegue/rollback (4–5).
6. Plan a 6 meses, hardware, riesgos, infraestructura (4).
7. Esquema de planta (2) y tres estaciones (1).
8. Estimación de datos (2).
9. Limitaciones honestas (1) y referencias (1).
Anexos (no cuentan): tablas de evidencia, JSON completos.
Fuentes de contenido: `docs/ESTADO_Y_ALCANCE.md`, `ARQUITECTURA_Y_OPERACION.md`, `PLAN_DATOS_MODO_B.md`, `evidence/`.
Cada cifra del informe debe salir de un archivo de `evidence/` o de una prueba que ustedes ejecuten; lo que no se ejecutó se escribe como propuesta.

---
## Presentación
Seguir `docs/GUION_PRESENTACION.md`. Ensayar una vez completa por el túnel, con la misma computadora y red que se usarán. Llevar un plan B: video o capturas de una corrida buena por si cae la red.

---
## Reentrenar (solo si hace falta; requiere las fotos originales)
Cuadernos de Kaggle en `docs/`, en este orden: `autoetiquetar_hoja_kaggle.ipynb` → `entrenar_localizador_kaggle.ipynb` → `entrenar_defectos_sinteticos_kaggle.ipynb` (Importar con *File → Import Notebook*; GPU T4; dataset `inmycasa` con las fotos y dataset con el código). Las fotos originales y las máscaras **no** vienen en el paquete: colóquenlas en `datos_originales/`. Tras reentrenar, **nunca** sobrescriban los modelos actuales: guarden nuevos archivos con su manifiesto y ejecuten `python scripts/doctor.py`.
