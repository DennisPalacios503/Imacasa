'use strict';
const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
const MAX_BYTES = 12 * 1024 * 1024;
const DEFAULT_LOCATION_NOTE = 'El contorno azul aparecerá al inspeccionar. Representa la superficie localizada, nunca una caja de defecto.';
const REGION_LABELS = {
  automatic_controlled: 'Automática · captura controlada',
  automatic_learned: 'Automática · localizador entrenado',
  alpha: 'Máscara previa (PNG con alfa) · evidencia',
  manual: 'Manual · solo depuración por API',
  full_frame: 'Imagen completa · solo depuración por API',
};
let auth = '', current = null, currentInfo = {}, image = null, busy = false, located = null, answer = null;

async function api(path, options = {}) {
  const response = await fetch(path, {...options, headers: {...options.headers, Authorization: auth}});
  if (!response.ok) {
    let message = `El servicio respondió ${response.status}.`, code = '';
    try {
      const body = await response.json();
      message = typeof body.detail === 'string' ? body.detail : (body.detail?.reason || message);
      code = body.detail?.code || '';
    } catch { /* se conserva el código HTTP */ }
    if (response.status === 401) message = 'Revisá usuario y contraseña.';
    if (response.status === 429) message = 'Hay otra inspección en curso. Esperá unos segundos y repetí.';
    const error = new Error(message);
    error.code = code;
    throw error;
  }
  return response;
}

function setBusy(value) {
  busy = value;
  document.querySelectorAll('#workspace button,#file').forEach(el => { el.disabled = value; });
  if (!value) {
    $('run').disabled = !current;
  }
}

function draw() {
  if (!image) return;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(image, 0, 0);
  if (located?.polygon) {
    ctx.beginPath();
    located.polygon.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.strokeStyle = '#159ff5';
    ctx.lineWidth = Math.max(3, canvas.width / 350);
    ctx.stroke();
  }
}

function setResult(text, kind) {
  $('result').textContent = text;
  $('result').className = 'result ' + kind;
}

function resetResult() {
  answer = null; located = null;
  setResult('En espera', 'neutral');
  $('explanation').textContent = 'La estación primero debe localizar una superficie compatible.';
  $('verdicttag').textContent = '';
  $('locationnote').textContent = DEFAULT_LOCATION_NOTE;
  $('review').replaceChildren();
  $('scorebar').style.width = '0';
  for (const id of ['regionsource', 'score', 'threshold', 'anomaly', 'latency', 'coverage']) $(id).textContent = '—';
}

function showLocation(metadata, milliseconds) {
  located = metadata;
  draw();
  const timing = Number.isFinite(milliseconds) ? ` · ${milliseconds.toFixed(0)} ms` : '';
  $('locationnote').textContent = `Superficie localizada automáticamente · ${metadata.windows} ventanas previstas${timing}. El contorno azul no identifica defectos.`;
}

function failure(error) {
  $('status').textContent = error.message;
  if (error.code === 'CAPTURE_NOT_INSPECTABLE') {
    setResult('Repetir captura', 'retry');
    $('explanation').textContent = 'No se ejecutó la clasificación. Recolocá una sola hoja, despejá el fondo o revisá la iluminación.';
    $('verdicttag').textContent = 'Sin veredicto: una captura incompatible nunca se clasifica como OK.';
  } else {
    setResult('Sin resultado', 'neutral');
    $('explanation').textContent = 'La inspección no se completó. Revisá el estado del servicio y repetí.';
  }
}

async function load(blob, name, info = {}) {
  if (busy) return;
  if (blob.size > MAX_BYTES) { $('status').textContent = 'La captura supera el límite de 12 MB.'; return; }
  const url = URL.createObjectURL(blob), candidate = new Image();
  setBusy(true);
  try {
    await new Promise((resolve, reject) => {
      candidate.onload = resolve;
      candidate.onerror = () => reject(new Error('No se pudo abrir la imagen. Usá PNG o JPEG.'));
      candidate.src = url;
    });
    if (Math.min(candidate.naturalWidth, candidate.naturalHeight) < 48 || Math.max(candidate.naturalWidth, candidate.naturalHeight) > 4096) {
      throw new Error('La imagen debe medir entre 48 y 4096 píxeles por lado.');
    }
    image = candidate;
    current = new File([blob], name, {type: blob.type});
    currentInfo = info;
    canvas.width = image.naturalWidth; canvas.height = image.naturalHeight;
    canvas.hidden = false; $('placeholder').hidden = true;
    resetResult(); draw();
    $('status').textContent = `${name} cargada. Pulsá Inspeccionar automáticamente.`;
  } catch (error) {
    $('status').textContent = error.message;
  } finally {
    URL.revokeObjectURL(url);
    setBusy(false);
  }
}

$('loginform').onsubmit = async event => {
  event.preventDefault();
  $('loginerror').textContent = '';
  const bytes = new TextEncoder().encode($('user').value + ':' + $('password').value);
  auth = 'Basic ' + btoa(String.fromCharCode(...bytes));
  const button = event.target.querySelector('button');
  button.disabled = true;
  try {
    await api('/info');
    $('login').hidden = true; $('workspace').hidden = false; $('password').value = '';
    setBusy(false);
  } catch (error) {
    auth = '';
    $('loginerror').textContent = error.message;
  } finally {
    button.disabled = false;
  }
};
$('logout').onclick = () => { auth = ''; location.reload(); };
$('file').onchange = () => { const file = $('file').files[0]; if (file) load(file, file.name); };
$('run').onclick = async () => {
  if (!current || busy) return;
  resetResult(); setBusy(true);
  const started = performance.now();
  const update = () => { $('status').textContent = `Localizando e inspeccionando… ${Math.floor((performance.now() - started) / 1000)} s. En CPU puede tardar.`; };
  update();
  const timer = setInterval(update, 1000), controller = new AbortController(), timeout = setTimeout(() => controller.abort(), 600000);
  try {
    const body = new FormData();
    body.append('file', current); body.append('region_mode', 'auto'); body.append('evidence', 'false');
    answer = await (await api('/predict', {method: 'POST', body, signal: controller.signal})).json();
    if (answer.localization) showLocation(answer.localization);
    $('regionsource').textContent = REGION_LABELS[answer.region_source] || answer.region_source;
    const isOk = answer.verdict === 'OK';
    const learned = answer.verdict_source === 'synthetic-classifier' && answer.classifier;
    const score = learned ? answer.classifier.score : answer.anomaly_score;
    const threshold = learned ? answer.classifier.threshold : answer.threshold;
    setResult(answer.verdict, isOk ? 'ok' : 'defect');
    $('explanation').textContent = learned
      ? (isOk
        ? 'El clasificador no marca ventanas con defecto sintético. No certifica conformidad: aplicar el proceso de calidad establecido.'
        : 'El clasificador marca ventanas parecidas a los defectos sintéticos con que se entrenó. No es un defecto confirmado ni indica su ubicación; requiere revisión humana.')
      : (isOk
        ? 'No supera el umbral experimental de distancia visual. No certifica conformidad: aplicar el proceso de calidad establecido.'
        : 'Supera el umbral experimental: diferencia visual frente a dos referencias provisionales. No es un defecto confirmado ni indica su ubicación; requiere revisión humana.');
    $('verdicttag').textContent = learned
      ? 'Veredicto experimental · modo A · entrenado con defectos sintéticos · sin validación industrial.'
      : 'Veredicto experimental · modo A · sin validación industrial.';
    $('scorelabel').textContent = learned ? 'Puntuación del clasificador' : 'Distancia visual p95';
    $('thresholdlabel').textContent = learned ? 'Umbral del clasificador' : 'Umbral provisional';
    $('score').textContent = score.toFixed(4);
    $('anomaly').textContent = `${answer.anomaly_score.toFixed(4)} / ${answer.threshold.toFixed(4)}`;
    $('threshold').textContent = threshold.toFixed(4);
    $('latency').textContent = (answer.inference_ms / 1000).toFixed(2) + ' s';
    $('coverage').textContent = (answer.region_coverage * 100).toFixed(1) + ' %';
    $('scorebar').style.width = Math.min(100, 50 * score / threshold) + '%';
    $('scorebar').style.background = isOk ? '#087b80' : '#a34f0b';
    for (const reason of answer.review_reasons || []) { const li = document.createElement('li'); li.textContent = reason; $('review').append(li); }
    $('status').textContent = 'Inspección terminada.';
  } catch (error) {
    if (error.name === 'AbortError') error.message = 'Tiempo de espera agotado. Revisá el estado del servicio antes de repetir.';
    failure(error);
  } finally {
    clearInterval(timer); clearTimeout(timeout); setBusy(false); draw();
  }
};

