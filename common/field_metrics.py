"""Nodal-field and projected-footprint metrics used in the manuscript evaluation."""

from __future__ import annotations

import numpy as np

from .footprint import dimensions
from .mesh import CLIP
from .model import nodal_area, projected


def _iou(a, b):
    return float((a & b).sum() / (a | b).sum())


def metrics(data, truth, prediction, ref, image, extent):
    p, q = truth[..., 0], prediction[..., 0]
    target, estimated = p >= CLIP, q >= CLIP
    error = abs(p - q)
    force = (nodal_area(*projected(data, prediction)) * q).sum()
    result = {
        "contact_mae_mpa": float(error[target].mean()),
        "contact_rmse_mpa": float(np.sqrt(np.mean(error[target] ** 2))),
        "union_mae_mpa": float(error[target | estimated].mean()),
        "relative_l2": float(np.sqrt(np.sum(error**2) / np.sum(p.astype(float) ** 2))),
        "node_iou": _iou(target, estimated),
        "footprint_iou": _iou(ref > 0, image > 0),
        "projected_contact_mae_mpa": float(abs(ref - image)[ref > 0].mean()),
        "force_ape_pct": float(100 * abs(force / data["force"] - 1)),
        "ref_peak_mpa": float(p.max()), "pred_peak_mpa": float(q.max()),
        "peak_abs_mpa": float(abs(p.max() - q.max())),
    }
    for i, axis in enumerate("xyz", 1):
        result[f"contact_d{axis}_mae_mm"] = float(abs(prediction[..., i] - truth[..., i])[target].mean())
    actual = dimensions(ref, extent, data["profile"])
    predicted = dimensions(image, extent, data["profile"])
    for key, value in actual.items():
        result[f"ref_{key}"] = value
        result[f"pred_{key}"] = predicted[key]
        if key.startswith("regions"):
            continue
        delta = None if value is None or predicted[key] is None else abs(predicted[key] - value)
        result[f"abs_{key}"] = delta
        result[f"ape_{key}_pct"] = None if delta is None else 100 * delta / value
    return result


def summarize(rows):
    summary = {"jobs": len(rows)}
    for key in rows[0]:
        if key in ("job", "model") or key.startswith(("ref_", "pred_")):
            continue
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            summary[key] = dict(n=len(values), mean=float(np.mean(values)),
                                median=float(np.median(values)), p90=float(np.percentile(values, 90)),
                                min=float(min(values)), max=float(max(values)))
    return summary
