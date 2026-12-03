"""Monitoreo descriptivo de solicitudes; las predicciones no son etiquetas QA."""
import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def summarize(paths):
    records, invalid, rejected = [], 0, 0
    for path in paths:
        for line in path.read_text(encoding='utf8').splitlines():
            try:
                r = json.loads(line)
                if r.get('event') == 'capture_rejected':
                    rejected += 1
                    continue
                if r['verdict'] not in {'OK', 'DEFECTO'}:
                    raise ValueError('Veredicto desconocido')
                for key in ['anomaly_score', 'threshold', 'inference_ms', 'region_coverage']:
                    if not math.isfinite(r[key]):
                        raise ValueError('Valor no finito')
                if r['threshold'] <= 0:
                    raise ValueError('Umbral inválido')
                records.append(r)
            except (ValueError, KeyError, TypeError):
                invalid += 1
    if not records:
        if rejected:
            return {'requests': 0, 'rejected_captures': rejected, 'invalid_lines': invalid,
                    'predicted_defect_rate': None, 'median_inference_ms': None,
                    'interpretation': 'Solo capturas rechazadas: no hubo clasificación ni se puede calcular tasa de defecto.',
                    'industrial_validation': False}
        raise ValueError('No hay registros de inferencia válidos.')
    n = len(records)
    times = [r['inference_ms'] for r in records]
    return {'requests': n, 'rejected_captures': rejected, 'invalid_lines': invalid,
            'unique_image_hashes': len({r.get('image_sha256') for r in records if r.get('image_sha256')}),
            'physical_pieces': None,
            'predicted_defect_rate': sum(r['verdict'] == 'DEFECTO' for r in records) / n,
            'near_threshold_rate': sum(abs(r['anomaly_score'] - r['threshold']) / r['threshold'] < .05 for r in records) / n,
            'low_coverage_rate': sum(r['region_coverage'] < .85 for r in records) / n,
            'median_inference_ms': statistics.median(times), 'p95_inference_ms': float(np.quantile(times, .95)),
            'model_hash_counts': dict(Counter(r.get('model_sha256', 'unknown') for r in records)),
            'data_version_counts': dict(Counter(r.get('data_version', 'unknown') for r in records)),
            'interpretation': 'Solicitudes, no piezas independientes. Tasa predicha no equivale a tasa real de defecto. '
                              'Márgenes 5% y cobertura 85% son disparadores provisionales de revisión, no criterios QA.',
            'drift_detected': None,
            'drift_policy': 'Comparar periodos de captura equivalentes; cambios persistentes de puntuación, '
                            'cobertura o tasa de avisos disparan investigación humana. Sin base estable no diagnosticar drift.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, default=ROOT / 'evidence/monitoring_summary.json')
    args = parser.parse_args()
    result = summarize(args.logs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
