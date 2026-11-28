"""Evaluation helpers: CSV I/O and reconstruction-error metrics.

`metrics` keeps failed, rejected and missing estimates in the denominator, so
failure fractions are never hidden by conditioning on successful fits.
"""
from pathlib import Path
import csv
import numpy as np


def csv_write(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def csv_read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def metrics(rows):
    """Summarise reconstructions joined with truth columns (true_FN_N, true_FT_N, true_mu)."""
    out = dict(attempted=len(rows), accepted=sum(r['status'] == 'accepted' for r in rows),
               failed_or_rejected=sum(r['status'] != 'accepted' for r in rows),
               failure_fraction=sum(r['status'] != 'accepted' for r in rows)/len(rows),
               at_bound_fraction=sum(bool(r['at_bounds']) for r in rows)/len(rows),
               saturation_fraction=sum(bool(r['saturated']) for r in rows)/len(rows))
    for axis, true in [('FN', 'true_FN_N'), ('FT', 'true_FT_N'), ('mu', 'true_mu')]:
        key = axis+'_N' if axis != 'mu' else 'mu'
        valid = [r for r in rows if r.get(key) is not None and np.isfinite(r[key])]
        e = np.array([r[key]-r[true] for r in valid]); prefix = axis
        out[prefix+'_finite_estimates'] = len(valid)
        out[prefix+'_RMSE'] = float(np.sqrt(np.mean(e*e))) if len(e) else None
        out[prefix+'_unconditional_RMSE'] = out[prefix+'_RMSE'] if len(valid) == len(rows) else None
        out[prefix+'_bias'] = float(np.mean(e)) if len(e) else None
        out[prefix+'_max_abs'] = float(np.max(abs(e))) if len(e) else None
    for key in ['captured_power', 'singular_min']:
        values = [r[key] for r in rows if r.get(key) is not None]
        out[key+'_min'] = min(values) if values else None
        out[key+'_median'] = float(np.median(values)) if values else None
    out['mu_tolerance_fraction_all_attempts'] = sum(
        r.get('mu') is not None and r['status'] == 'accepted' and abs(r['mu']-r['true_mu']) < .02
        for r in rows)/len(rows)
    return out
