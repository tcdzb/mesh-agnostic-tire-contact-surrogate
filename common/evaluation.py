"""Shared inference-to-metric evaluation pipeline for MCSM and MRSM."""

from __future__ import annotations

import json

import numpy as np

from . import block_metrics
from . import estimator as es
from . import field_metrics
from .footprint import CONTACT_BAND, footprints, groove_nodes, reference_without_frame_offset


def evaluate_prediction(data, prediction, job="", pitch=es.PITCH, clip=es.CLIP,
                        band=CONTACT_BAND, keep_groove_walls=False, recentre_reference=True):
    """Evaluate one predicted field ``(N_t, M, 4)`` against the stored FE truth.

    Mirrors the paper evaluation protocol: the FE reference is optionally recentred
    laterally, groove-wall contact is dropped from the footprint, and both nodal-field
    and block-level metrics are returned.
    """
    data = dict(data)
    truth = data.pop("truth")
    prediction = np.asarray(prediction, dtype="f8")
    if prediction.shape != truth.shape:
        raise ValueError(f"Prediction shape {prediction.shape} != truth shape {truth.shape}")
    fields = {"FE": truth, "prediction": prediction}
    offset = 0.0
    if recentre_reference:
        fields["FE"], offset = reference_without_frame_offset(data, truth)

    analysis = {}
    for key, field in fields.items():
        x = data["profile"][:, 1, None] * np.sin(data["angle"]) - field[..., 3]
        y = data["profile"][:, 0, None] + field[..., 2]
        analysis[key] = es.analyze_field(x, y, field[..., 0], pitch, clip)

    images, extent = footprints(data, fields, band=band,
                                grooves=None if keep_groove_walls else groove_nodes(data))
    block_row = block_metrics.compare_job(job, analysis["FE"], analysis["prediction"])
    error_rows = block_metrics.block_error_rows(job, analysis["FE"], analysis["prediction"])
    field_row = field_metrics.metrics(data, truth, prediction, images["FE"], images["prediction"], extent)
    field_row.update(job=job)
    return dict(block_per_job=block_row, block_errors=error_rows, field_metrics=field_row,
                recentre_offset=offset)


def summarize_evaluation(field_rows, block_rows, block_error_rows):
    """Aggregate field and block metrics over the evaluated cases."""
    return dict(block=block_metrics.summarize(block_rows, block_error_rows),
                field=field_metrics.summarize(field_rows))


def _json_ready(value):
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, payload):
    path.write_text(json.dumps(_json_ready(payload), ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
