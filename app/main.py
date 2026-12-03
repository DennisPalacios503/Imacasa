import hashlib
import io
import json
import logging
import os
import secrets
import threading
import time
import uuid
import warnings
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from typing import Literal

from app.vision import THRESHOLD, VisionEngine
from app.localization import LEARNED_POLICY, LOCALIZER_PATH, CaptureRejected, PROFILE, PROFILE_SHA256, locate_surface, resolve_region

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 12 * 1024 * 1024
APP_VERSION = '0.6.7'
EXAMPLES = ('PC08_159.png', 'PC08_162.png', 'PC08_164.png', 'PC08_164_brillo_0_8.png',
            'auto_PC08_159.png', 'auto_PC08_162.png', 'auto_PC08_164.png')
Image.MAX_IMAGE_PIXELS = 16_000_000
security = HTTPBasic()


def decode_upload(file):
    raw = file.file.read(MAX_BYTES + 1)
    if not raw or len(raw) > MAX_BYTES:
        raise HTTPException(413 if raw else 422, 'Imagen vacía o mayor de 12 MB')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            image = Image.open(io.BytesIO(raw))
            if image.format not in {'PNG', 'JPEG'}:
                raise ValueError('Solo se admiten PNG y JPEG.')
            image.load()
            image = ImageOps.exif_transpose(image)
            image = image.convert('RGBA' if 'A' in image.getbands() or 'transparency' in image.info else 'RGB')
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(422, 'Imagen PNG/JPEG inválida o dimensiones excesivas') from None
    return raw, image


class Prediction(BaseModel):
    verdict: Literal['OK', 'DEFECTO']
    confidence: float = Field(ge=0, le=1)
    mode: Literal['a'] = 'a'
    image_size: list[int]
    inference_ms: float = Field(ge=0)
    anomaly_score: float
    threshold: float
    windows: int
    region_coverage: float
    request_id: str
    model_version: str
    data_version: str
    model_sha256: str
    confidence_kind: str = 'indice_de_separacion_no_calibrado'
    industrial_validation: bool = False
    region_source: str
    region_polygon: list[list[float]] | None = None
    image_sha256: str
    policy_sha256: str
    review_reasons: list[str] = Field(default_factory=list)
    window_evidence: list[dict] | None = None
    localization: dict | None = None
    verdict_source: str = 'anomaly-detector'
    anomaly_verdict: Literal['OK', 'DEFECTO'] | None = None
    classifier: dict | None = None
    application_version: str = APP_VERSION


def localizer_info():
    from app.localization import load_localizer
    loaded = load_localizer()
    if loaded is None:
        return {'active': 'geometrico-fondo-controlado', 'learned': None}
    return {'active': LEARNED_POLICY['method'], 'sha256': loaded[2], 'file': LOCALIZER_PATH.name,
            'policy': LEARNED_POLICY,
            'scope': 'Segmentador ajustado a 29 fotos de una sola sesión con máscaras automáticas revisadas a ojo; '
                     'IoU 0,90 en 5 fotos de esa sesión contra máscaras automáticas. No mide defectos ni generalización.'}


def create_app(engine=None):
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        if not os.getenv('API_USER') or not os.getenv('API_PASSWORD'):
            raise RuntimeError('Configurar API_USER y API_PASSWORD antes de iniciar.')
        app.state.engine = engine if engine is not None else VisionEngine(os.getenv('MODEL_PATH', str(ROOT / 'models/modelo_v2.pt')))
        logdir = Path(os.getenv('LOG_DIR', str(ROOT / 'logs')))
        logdir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(logdir / 'predictions.jsonl', maxBytes=5_000_000, backupCount=3, encoding='utf8')
        logger = logging.getLogger('pc08.' + uuid.uuid4().hex)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.addHandler(handler)
        app.state.logger = logger
        try:
            yield
        finally:
            handler.close()
            logger.removeHandler(handler)

    app = FastAPI(title='PC08 · demo de inspección', version=APP_VERSION, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    def authenticate(credentials: HTTPBasicCredentials = Depends(security)):
        valid_user = secrets.compare_digest(credentials.username.encode(), os.environ.get('API_USER', '').encode())
        valid_pass = secrets.compare_digest(credentials.password.encode(), os.environ.get('API_PASSWORD', '').encode())
        if not (valid_user and valid_pass):
            raise HTTPException(401, 'Credenciales incorrectas', headers={'WWW-Authenticate': 'Basic'})

    @app.middleware('http')
    async def request_limit(request, call_next):
        from fastapi.responses import JSONResponse
        length = request.headers.get('content-length')
        if length:
            try:
                if int(length) > MAX_BYTES + 65536:
                    return JSONResponse({'detail': 'Archivo demasiado grande'}, status_code=413)
            except ValueError:
                return JSONResponse({'detail': 'Longitud inválida'}, status_code=400)
        response = await call_next(request)
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        return response

    @app.get('/health')
    def health():
        return {'status': 'ok'}

    @app.get('/')
    def home():
        return FileResponse(ROOT / 'app/static/index.html')

    @app.get('/ui.js')
    def ui_script():
        return FileResponse(ROOT / 'app/static/ui.js', media_type='text/javascript')

    @app.get('/info', dependencies=[Depends(authenticate)])
    def info():
        engine = app.state.engine
        return {'team': 'Equipo PC08', 'station': 'PC08', 'version': APP_VERSION, 'mode': 'a',
                'model': 'WideResNet50-2 + ventanas y vecino más cercano, variante experimental',
                'verdict_source': getattr(engine, 'verdict_source', 'anomaly-detector'),
                'model_version': getattr(engine, 'model_version', 'local-window-v0.2'),
                'data_version': getattr(engine, 'data_version', 'pc08-provisional-2ref-v1'),
                'model_sha256': engine.sha256, 'threshold': getattr(engine, 'threshold', THRESHOLD),
                'policy_sha256': getattr(engine, 'policy_sha256', 'test-only'),
                'runtime': getattr(app.state.engine, 'runtime', {'device': 'test-double'}),
                'timestamp': datetime.now(timezone.utc).isoformat(),
                'confidence_kind': 'indice_de_separacion_no_calibrado',
                'industrial_validation': False,
                'fitting': {'kind': 'banco no paramétrico de características',
                            'extractor': 'ImageNet congelado; sin actualización de pesos',
                            'references': list(getattr(engine, 'banks', {})),
                            'independent_validation': False},
                'input': 'RGB en fondo controlado: localización automática; polígono manual o PNG con alfa: superficie suministrada.',
                'localizer': localizer_info(),
                'localization_profile': PROFILE, 'localization_profile_sha256': PROFILE_SHA256,
                'other_stations': {'PC10': 'solo diseño', 'PC12': 'solo diseño'}}

    @app.get('/examples/{sample}', dependencies=[Depends(authenticate)])
    def example(sample: str):
        if sample not in EXAMPLES:
            raise HTTPException(404, 'Ejemplo no encontrado')
        return FileResponse(ROOT / 'examples' / sample)

    def reject_capture(raw, reason):
        app.state.logger.info(json.dumps({'event': 'capture_rejected', 'timestamp': datetime.now(timezone.utc).isoformat(),
                                         'image_sha256': hashlib.sha256(raw).hexdigest(), 'reason': reason,
                                         'profile_sha256': PROFILE_SHA256}, ensure_ascii=False))
        raise HTTPException(422, {'code': 'CAPTURE_NOT_INSPECTABLE', 'inspected': False, 'reason': reason})

    @app.post('/locate', dependencies=[Depends(authenticate)])
    def locate(file: UploadFile = File(...)):
        start = time.perf_counter()
        raw, image = decode_upload(file)
        try:
            _, metadata, _ = locate_surface(image)
        except ValueError as exc:
            reject_capture(raw, str(exc))
        return {'capture_status': 'accepted_for_demo', 'image_size': list(image.size),
                'localization_ms': round(1000 * (time.perf_counter() - start), 2),
                'image_sha256': hashlib.sha256(raw).hexdigest(), 'localization': metadata}

    @app.post('/predict', response_model=Prediction, response_model_exclude_none=True, dependencies=[Depends(authenticate)])
    def predict(file: UploadFile = File(...), roi: str | None = Form(None), evidence: bool = Form(False),
                region_mode: str = Form('auto')):
        started = time.perf_counter()
        raw, image = decode_upload(file)
        try:
            polygon = json.loads(roi) if roi is not None else None
            if roi is not None and polygon is None:
                raise ValueError('La región no puede ser null')
        except (ValueError, TypeError):
            raise HTTPException(422, 'Región inválida; enviar una lista JSON de puntos [x,y]') from None
        if not lock.acquire(blocking=False):
            raise HTTPException(429, 'Hay otra inspección en curso. Intentá de nuevo en unos segundos.', headers={'Retry-After': '2'})
        try:
            surface, effective_polygon, region_source, localization = resolve_region(image, polygon, region_mode)
            result = app.state.engine.predict(surface, effective_polygon, include_evidence=evidence)
        except CaptureRejected as exc:
            reject_capture(raw, str(exc))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        finally:
            lock.release()
        engine = app.state.engine
        reasons = ['Referencias y umbral sin validación industrial: revisión humana requerida.']
        if localization:
            if region_source == 'automatic_learned':
                reasons.append('Localización con segmentador entrenado con pocas fotos de una sola sesión; generalización no medida. Umbral heredado de regiones manuales, pendiente de calibración en capturas reales.')
            else:
                reasons.append('Localización geométrica experimental; no verifica identidad semántica. Umbral heredado de regiones manuales, pendiente de calibración en capturas reales.')
        if abs(result['anomaly_score'] - result['threshold']) / result['threshold'] < .05:
            reasons.append('Puntuación próxima al umbral (margen relativo menor de 5%, criterio operativo provisional).')
        if result['region_coverage'] < .85:
            reasons.append('Menos del 85% de la región quedó cubierto por ventanas (criterio operativo provisional).')
        result.update(mode='a', image_size=list(image.size), inference_ms=round((time.perf_counter() - started) * 1000, 2),
                      request_id=uuid.uuid4().hex, model_version=getattr(engine, 'model_version', 'local-window-v0.2'),
                      data_version=getattr(engine, 'data_version', 'pc08-provisional-2ref-v1'), model_sha256=engine.sha256,
                      policy_sha256=getattr(engine, 'policy_sha256', 'test-only'), review_reasons=reasons,
                      region_polygon=polygon, image_sha256=hashlib.sha256(raw).hexdigest(),
                      region_source=region_source, localization=localization)
        response = Prediction(**result)
        app.state.logger.info(json.dumps({'timestamp': datetime.now(timezone.utc).isoformat(),
                                         'image_sha256': hashlib.sha256(raw).hexdigest(),
                                         **response.model_dump(exclude={'window_evidence'})}, ensure_ascii=False))
        return response

    return app


app = create_app()
