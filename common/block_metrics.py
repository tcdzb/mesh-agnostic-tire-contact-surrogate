"""Block-level footprint metrics for left / centre / right contact blocks."""

from __future__ import annotations

import numpy as np

from . import estimator as es

SIDES = ("left", "center", "right")
# metric key in the block dict -> (short name used in columns, display name, unit)
METRICS = {
    "chord_mm": ("chord_mm", "chord length", "mm"),
    "mean_pressure_pixel_mpa": ("mean_p_mpa", "mean pressure (area-weighted pixels)", "MPa"),
    "mean_pressure_node_mpa": ("node_mean_p_mpa", "mean pressure (mean contact nodes)", "MPa"),
}


def stats(ref, pred):
    ref = np.asarray(ref, dtype="f8")
    pred = np.asarray(pred, dtype="f8")
    ok = np.isfinite(ref) & np.isfinite(pred)
    ref, pred = ref[ok], pred[ok]
    if not len(ref):
        return None
    err = pred - ref
    ae = np.abs(err)
    ape = 100.0 * ae / np.abs(ref)
    return dict(n=int(len(ref)), ref_mean=float(ref.mean()), pred_mean=float(pred.mean()),
                bias=float(err.mean()), mae=float(ae.mean()), rmse=float(np.sqrt((err ** 2).mean())),
                median_ae=float(np.median(ae)), p90_ae=float(np.percentile(ae, 90)), max_ae=float(ae.max()),
                mape_pct=float(ape.mean()), median_ape_pct=float(np.median(ape)),
                p90_ape_pct=float(np.percentile(ape, 90)), max_ape_pct=float(ape.max()))


def compare_job(job, ref, pred):
    """Compare one predicted field against the FE reference for one job."""
    row = dict(job=job)
    rt, pt = es.target_blocks(ref["blocks"]), es.target_blocks(pred["blocks"])
    nr, npb = ref["overall"]["n_blocks"], pred["overall"]["n_blocks"]
    row.update(n_blocks_ref=nr, n_blocks_pred=npb, blocks_match=bool(nr == npb))
    for side in SIDES:
        rb, pb = rt[side], pt[side]
        for key, (short, _, _) in METRICS.items():
            r, p = rb[key], pb[key]
            row[f"ref_{side}_{short}"] = r
            row[f"pred_{side}_{short}"] = p
            row[f"err_{side}_{short}"] = p - r if np.isfinite(r) and np.isfinite(p) else None
            row[f"ape_{side}_{short}"] = (100.0 * abs(p - r) / abs(r)
                                          if np.isfinite(r) and np.isfinite(p) and r != 0 else None)
    # global footprint indicators
    for key, short, rv, pv in (
            ("area_mm2", "area_mm2", ref["overall"]["area_mm2"], pred["overall"]["area_mm2"]),
            ("mean_p_mpa", "overall_mean_p_mpa", ref["overall"]["mean_pressure_pixel_mpa"],
             pred["overall"]["mean_pressure_pixel_mpa"])):
        row[f"ref_{short}"] = rv
        row[f"pred_{short}"] = pv
        row[f"err_{short}"] = pv - rv
        row[f"ape_{short}"] = 100.0 * abs(pv - rv) / abs(rv) if rv else None
    return row


def block_error_rows(job, ref, pred):
    """Per-block (Y-sorted rank) errors; only meaningful when block counts match."""
    if ref["overall"]["n_blocks"] != pred["overall"]["n_blocks"]:
        return []
    rows = []
    for rank, (rb, pb) in enumerate(zip(ref["blocks"], pred["blocks"])):
        row = dict(job=job, block_rank=rank,
                   centroid_y_ref_mm=rb["centroid_y_mm"], centroid_y_pred_mm=pb["centroid_y_mm"])
        for key, (short, _, _) in METRICS.items():
            row[f"ref_{short}"] = rb[key]
            row[f"pred_{short}"] = pb[key]
            row[f"err_{short}"] = pb[key] - rb[key]
            row[f"abs_err_{short}"] = abs(pb[key] - rb[key])
            row[f"ape_{short}_pct"] = (100.0 * abs(pb[key] - rb[key]) / abs(rb[key])
                                       if rb[key] else None)
        rows.append(row)
    return rows


def summarize(per_job, block_rows):
    """Aggregate block error statistics for each scope and metric."""
    out = []
    items = []
    for side in SIDES:
        for key, (short, label, unit) in METRICS.items():
            items.append((f"{side}_{short}", f"{side} {label}", unit,
                          f"ref_{side}_{short}", f"pred_{side}_{short}"))
    items.append(("area_mm2", "footprint area", "mm2", "ref_area_mm2", "pred_area_mm2"))
    items.append(("overall_mean_p_mpa", "overall mean pressure (area-weighted)", "MPa",
                  "ref_overall_mean_p_mpa", "pred_overall_mean_p_mpa"))
    for scope, selected in (("all_jobs", per_job),
                            ("matched_structure", [r for r in per_job if r["blocks_match"]])):
        for name, label, unit, rk, pk in items:
            s = stats([r[rk] for r in selected], [r[pk] for r in selected])
            if s:
                out.append(dict(scope=scope, metric=name, label=label, unit=unit, **s))
    for key, (short, label, unit) in METRICS.items():
        s = stats([r[f"ref_{short}"] for r in block_rows], [r[f"pred_{short}"] for r in block_rows])
        if s:
            out.append(dict(scope="pooled_blocks_matched_structure",
                            metric=f"block_{short}", label=f"per-block (Y-ranked) {label}", unit=unit, **s))
    agg = {}
    for key, (short, label, unit) in METRICS.items():
        per = [np.mean([r[f"abs_err_{short}"] for r in block_rows if r["job"] == job])
               for job in sorted({r["job"] for r in block_rows})]
        per = [v for v in per if np.isfinite(v)]
        if per:
            agg[f"job_mean_block_abs_err_{short}"] = (float(np.mean(per)), label, unit)
    for name, (value, label, unit) in agg.items():
        out.append(dict(scope="matched_structure", metric=name,
                        label=f"job-averaged per-block error {label}", unit=unit,
                        n=len([r for r in per_job if r["blocks_match"]]),
                        ref_mean=None, pred_mean=None, bias=None, mae=value, rmse=None,
                        median_ae=None, p90_ae=None, max_ae=None, mape_pct=None,
                        median_ape_pct=None, p90_ape_pct=None, max_ape_pct=None))
    return out
