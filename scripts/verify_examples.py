#!/usr/bin/env python
"""Smoke-test the repository without weights.

Checks the three paired rare examples for MCSM (mixed-mesh cache) and MRSM
(triangular remeshed cache), verifies that MRSM geometry JSON re-encodes to the
distributed arrays, runs a deterministic untrained forward pass for both
architectures, and optionally runs real local checkpoints and the evaluation
pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from common.evaluation import evaluate_prediction, write_json
from common.inference import load_ensemble, predict, resolve_device
from common.model import MCSM, MRSM, network_inputs
from common.remesh import build

EXAMPLES = {
    "MCSM": ROOT / "MCSM" / "examples",
    "MRSM": ROOT / "MRSM" / "examples",
}
CONFIGS = {
    "MCSM": ROOT / "MCSM" / "config.json",
    "MRSM": ROOT / "MRSM" / "config.json",
}
MCSM_KEYS = {"profile", "angle", "pressure", "force", "rim", "half_width", "rubber", "layers", "inner",
             "graph_local", "graph_tokens", "graph_adj", "graph_region", "graph_size", "graph_rubber", "truth"}
MRSM_KEYS = MCSM_KEYS | {"source_s", "mesh_s", "section_y_r", "tread_index", "part_names",
                         "triangles", "triangles_part", "cords", "cords_part"}
MODEL_KEYS = {"MCSM": MCSM_KEYS, "MRSM": MRSM_KEYS}


def load_npz(path):
    with np.load(path) as handle:
        return {key: handle[key] for key in handle.files}


EXPECTED_CONFIG = {"channels": 67, "width": 96, "graph_channels": 24, "hops": 4}


def check_config(model):
    raw = json.loads(CONFIGS[model].read_text(encoding="utf-8"))
    for key, expected in EXPECTED_CONFIG.items():
        if raw.get(key) != expected:
            raise AssertionError(f"{model}/config.json: {key}={raw.get(key)!r}, expected {expected!r}")


def build_untrained(model, seed=42):
    torch.manual_seed(seed)
    check_config(model)
    return {"MCSM": MCSM, "MRSM": MRSM}[model]().eval()


def check_example(model, path, net, device):
    job = path.stem
    data = load_npz(path)
    expected_keys = MODEL_KEYS[model]
    missing = sorted(expected_keys - set(data))
    unexpected = sorted(set(data) - expected_keys)
    if missing or unexpected:
        raise AssertionError(f"{model}/{job}: missing keys {missing}, unexpected keys {unexpected}")
    if data["truth"].shape[:2] != (len(data["profile"]), len(data["angle"])):
        raise AssertionError(f"{model}/{job}: truth shape {data['truth'].shape} inconsistent with profile/angle")
    if data["truth"].shape[2] != 4:
        raise AssertionError(f"{model}/{job}: truth field must have 4 channels")

    truth = data.pop("truth")
    x, adjacent, section = network_inputs(data)
    if tuple(x.shape) != (len(data["profile"]), 67):
        raise AssertionError(f"{model}/{job}: encoded feature shape {tuple(x.shape)}")
    if (tuple(section.local.shape) != (len(data["profile"]), 4, 24)
            or tuple(section.tokens.shape) != (1, 64, 49)):
        raise AssertionError(f"{model}/{job}: invalid section graph encoding")
    if not torch.isfinite(x).all():
        raise AssertionError(f"{model}/{job}: non-finite input features")

    prediction = predict(data, [net], device=device)
    if prediction.shape != truth.shape:
        raise AssertionError(f"{model}/{job}: prediction shape {prediction.shape} != truth {truth.shape}")
    if not np.isfinite(prediction).all():
        raise AssertionError(f"{model}/{job}: non-finite prediction")
    if prediction[..., 0].min() < -1e-6:
        raise AssertionError(f"{model}/{job}: negative contact pressure from untrained forward pass")
    return data, truth, prediction


def wrong_format_guards(nets):
    mcsm_data = load_npz(sorted(EXAMPLES["MCSM"].glob("*.npz"))[0])
    mrsm_data = load_npz(sorted(EXAMPLES["MRSM"].glob("*.npz"))[0])
    mcsm_data.pop("truth")
    mrsm_data.pop("truth")
    for label, data, model in (("MCSM on MRSM input", mrsm_data, "MCSM"), ("MRSM on MCSM input", mcsm_data, "MRSM")):
        try:
            predict(data, [nets[model]], device=torch.device("cpu"))
        except ValueError as exc:
            if "mesh_s" not in str(exc):
                raise AssertionError(f"{label}: unexpected error message: {exc}") from exc
        else:
            raise AssertionError(f"{label}: expected a mesh-format ValueError")
    return "wrong-format guards raised the expected ValueError"


def check_geometry_roundtrip(atol=1e-6):
    count = 0
    for geometry_path in sorted(EXAMPLES["MRSM"].glob("*.geometry.json")):
        job = geometry_path.name.split(".")[0]
        reference_path = EXAMPLES["MRSM"] / f"{job}.npz"
        if not reference_path.exists():
            raise AssertionError(f"Missing MRSM NPZ for {geometry_path.name}")
        geometry = json.loads(geometry_path.read_text(encoding="utf-8"))
        if geometry.get("schema") != "tire-section-1":
            raise AssertionError(f"{geometry_path.name}: unexpected schema {geometry.get('schema')!r}")
        data, mesh = build(geometry)
        encoded = {**data, **mesh.arrays()}
        reference = load_npz(reference_path)
        extra = sorted(set(encoded) - set(reference))
        if extra:
            raise AssertionError(f"{job}: encoded keys absent from reference: {extra}")
        missing = sorted(set(reference) - set(encoded) - {"truth"})
        if missing:
            raise AssertionError(f"{job}: geometry-only encoding lacks {missing}")
        for key, value in encoded.items():
            other = reference[key]
            if value.shape != other.shape:
                raise AssertionError(f"{job}/{key}: shape {value.shape} != {other.shape}")
            if value.dtype.kind in "biufc":
                if not np.allclose(value.astype("f8"), other.astype("f8"), rtol=0, atol=atol):
                    diff = float(np.max(np.abs(value.astype("f8") - other.astype("f8"))))
                    raise AssertionError(f"{job}/{key}: re-encoding differs by {diff:.3g}")
            elif not np.array_equal(value, other):
                raise AssertionError(f"{job}/{key}: re-encoded labels differ")
        count += 1
        print(f"  PASS geometry -> NPZ: {geometry_path.name} -> {reference_path.name} "
              f"({len(encoded)} arrays matched, atol={atol:g})")
    if not count:
        raise AssertionError("No MRSM geometry JSON examples found")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoints-mcsm", default=None, help="Optional local MCSM checkpoint directory or .pt")
    parser.add_argument("--checkpoints-mrsm", default=None, help="Optional local MRSM checkpoint directory or .pt")
    parser.add_argument("--output", default=None, help="Optional JSON report path")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    started = time.perf_counter()
    print(f"Device: {device}")

    print("\n[1/3] Geometry JSON -> MRSM canonical triangular cache round-trip")
    roundtrip_count = check_geometry_roundtrip()

    print("\n[2/3] Example data contracts, encoders and untrained forward passes")
    nets = {model: build_untrained(model, seed=args.seed) for model in ("MCSM", "MRSM")}
    for model in ("MCSM", "MRSM"):
        files = sorted(EXAMPLES[model].glob("*.npz"))
        if not files:
            raise AssertionError(f"No {model} example NPZ files found")
        for path in files:
            data, truth, prediction = check_example(model, path, nets[model], device)
            print(f"  PASS {model} {path.stem}: input x={tuple(data['profile'].shape)}, "
                  f"encoded 67-d features + 24-d graph, prediction {prediction.shape}")
    print("  PASS " + wrong_format_guards(nets))

    print("\n[3/3] Optional local checkpoints")
    checkpoint_report = {}
    for model, checkpoints in (("MCSM", args.checkpoints_mcsm), ("MRSM", args.checkpoints_mrsm)):
        if not checkpoints:
            print(f"  {model}: skipped (no --checkpoints-{model.lower()} supplied)")
            continue
        real_nets = load_ensemble(checkpoints, model)
        print(f"  {model}: loaded {len(real_nets)} checkpoint(s) from {checkpoints}")
        rows = {}
        for path in sorted(EXAMPLES[model].glob("*.npz")):
            data = load_npz(path)
            truth = data.pop("truth")
            prediction = predict(data, real_nets, device=device)
            result = evaluate_prediction({**data, "truth": truth}, prediction, job=path.stem)
            fm = result["field_metrics"]
            rows[path.stem] = {key: fm[key] for key in ("contact_mae_mpa", "contact_rmse_mpa", "footprint_iou",
                                                        "ape_area_mm2_pct", "force_ape_pct")}
            print(f"    {path.stem}: contact MAE={fm['contact_mae_mpa']:.5f} MPa, "
                  f"footprint IoU={fm['footprint_iou']:.5f}, area APE={fm['ape_area_mm2_pct']:.3f}%")
        checkpoint_report[model] = {"checkpoints": str(checkpoints), "ensemble_size": len(real_nets), "metrics": rows}

    report = {
        "status": "PASS",
        "device": str(device),
        "geometry_roundtrips": roundtrip_count,
        "examples": {model: sorted(path.stem for path in EXAMPLES[model].glob("*.npz")) for model in EXAMPLES},
        "untrained_forward_pass": "PASS",
        "wrong_format_guards": "PASS",
        "checkpoints": checkpoint_report,
        "seconds": round(time.perf_counter() - started, 3),
    }
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, report)
        print(f"\nReport: {output}")
    print(f"\nALL CHECKS PASSED ({report['seconds']} s)")


if __name__ == "__main__":
    main()
