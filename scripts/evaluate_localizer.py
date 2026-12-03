"""Prueba el localizador entrenado sobre una carpeta de fotos y guarda un NUEVO informe en evidence/.

Informa cuántas fotos acepta/rechaza y por qué, separando fotos usadas en el ajuste de las no usadas.
No mide defectos ni generalización: solo describe el comportamiento sobre estas fotos.
Uso: python -m scripts.evaluate_localizer --images CARPETA [--manifest-auditoria manifiesto.csv] [--predict]
"""
import argparse
import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from app import localization

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--images', type=Path, required=True)
    ap.add_argument('--audit', type=Path, help='manifiesto.csv de la auditoría (clase_preliminar por foto)')
    ap.add_argument('--predict', action='store_true', help='además calcula el veredicto en las aceptadas')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    manifest = json.loads((ROOT / 'models/localizador_hoja_manifest.json').read_text(encoding='utf8'))
    fitted = set(manifest['train_images'])
    heldout = set(manifest['val_images'])
    audit = {}
    if a.audit:
        for row in csv.DictReader(a.audit.open(encoding='utf-8-sig')):
            audit[row['archivo'][:-4]] = row['clase_preliminar']
    engine = None
    if a.predict:
        from app.vision import VisionEngine
        engine = VisionEngine(str(ROOT / 'models/modelo_v2.pt'))
    rows = []
    for path in sorted(p for p in a.images.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')):
        key = re.search(r'(DSC\d+)', path.stem)
        key = key.group(1) if key else path.stem
        row = {'file': path.name, 'id': key, 'set': 'ajuste' if key in fitted else ('examen' if key in heldout else 'no_usada'),
               'audit_class': audit.get(key)}
        t0 = time.perf_counter()
        try:
            surface, meta = localization.locate_blade_learned(Image.open(path).convert('RGB'))
            row.update(status='aceptada', confidence=round(meta['confidence'], 3), area_fraction=round(meta['area_fraction'], 4),
                       touches_frame_edge=meta['touches_frame_edge'])
            if engine is not None:
                res = engine.predict(surface, None)
                row.update(verdict=res['verdict'], verdict_source=res.get('verdict_source'), anomaly_verdict=res.get('anomaly_verdict'),
                           anomaly_score=round(res['anomaly_score'], 4))
                if res.get('classifier'):
                    row['classifier_score'] = round(res['classifier']['score'], 5)
        except localization.CaptureRejected as exc:
            row.update(status='rechazada', reason=str(exc))
        row['ms'] = round(1000 * (time.perf_counter() - t0))
        rows.append(row)
        print(row['id'], row['set'], row['status'], row.get('verdict', ''), row.get('confidence', ''), flush=True)

    def count(sel):
        sub = [r for r in rows if sel(r)]
        return {'total': len(sub), 'aceptadas': sum(r['status'] == 'aceptada' for r in sub)}
    summary = {'todas': count(lambda r: True),
               'por_conjunto': {s: count(lambda r, s=s: r['set'] == s) for s in ('ajuste', 'examen', 'no_usada')},
               'por_clase_auditoria': {c: count(lambda r, c=c: r['audit_class'] == c) for c in sorted({r['audit_class'] for r in rows if r['audit_class']})}}
    out = ROOT / 'evidence' / f"localizador_v1_sobre_fotos{'_' + a.tag if a.tag else ''}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
    out.write_text(json.dumps({'localizer_sha256': manifest['sha256'], 'resumen': summary, 'fotos': rows,
                               'alcance': 'Comportamiento sobre las fotos del equipo. No mide defectos, precisión ni generalización. '
                                          'Un veredicto DEFECTO no es un defecto físico confirmado.'},
                              ensure_ascii=False, indent=1), encoding='utf8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print('->', out)


if __name__ == '__main__':
    main()
