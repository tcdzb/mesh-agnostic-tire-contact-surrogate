#!/usr/bin/env python
"""Evaluate MCSM or MRSM predictions on example cases with the paper metrics.

Outputs per-case field metrics, block metrics, and summary tables following the
manuscript evaluation protocol.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from common import estimator as es
from common.evaluation import evaluate_prediction, summarize_evaluation, write_json
from common.footprint import CONTACT_BAND
from common.inference import load_ensemble, predict, resolve_device

MODEL_DIR = {"MCSM": ROOT / "MCSM", "MRSM": ROOT / "MRSM"}


def input_files(path):
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.npz"))
    elif path.is_file():
        files = [path]
    else:
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if not files:
        raise FileNotFoundError(f"No .npz inputs found in {path}")
    return files


def _value(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if row.get(key) is None else _value(row.get(key))) for key in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=str.upper, choices=("MCSM", "MRSM"))
    parser.add_argument("--data", default=None, help="NPZ file or directory (default: <MODEL>/examples)")
    parser.add_argument("--checkpoints", required=True, help="Local checkpoint directory with design-*.pt or one .pt file")
    parser.add_argument("--output", default=None, help="Output directory (default: outputs/evaluation_<MODEL>)")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pitch", type=float, default=es.PITCH, help="Footprint raster pitch (mm)")
    parser.add_argument("--clip", type=float, default=es.CLIP, help="Contact-pressure threshold (MPa)")
    parser.add_argument("--band", type=float, default=CONTACT_BAND,
                        help="Optional height band above the road plane (mm); default keeps every CPRESS surface")
    parser.add_argument("--keep-groove-walls", action="store_true",
                        help="Keep groove-wall CPRESS in the footprint (default: drop it)")
    parser.add_argument("--no-recentre-reference", dest="recentre_reference", action="store_false",
                        help="Keep rigid lateral assembly offsets of the FE reference")
    parser.set_defaults(recentre_reference=True)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    data_path = Path(args.data) if args.data else MODEL_DIR[args.model] / "examples"
    output_dir = Path(args.output) if args.output else ROOT / "outputs" / f"evaluation_{args.model}"
    output_dir.mkdir(parents=True, exist_ok=True)

    nets = load_ensemble(args.checkpoints, args.model)
    print(f"{args.model}: {len(nets)} checkpoint(s) from {args.checkpoints}; device={device}", flush=True)

    field_rows, block_rows, block_error_rows, recentred = [], [], [], {}
    started = time.perf_counter()
    for source in input_files(data_path):
        job = source.stem
        with np.load(source) as handle:
            data = {key: handle[key] for key in handle.files}
        if "truth" not in data:
            raise KeyError(f"{source} has no 'truth' array; evaluation requires reference labels")
        truth = data.pop("truth")
        prediction = predict(data, nets, device=device)
        result = evaluate_prediction(
            {**data, "truth": truth}, prediction, job=job,
            pitch=args.pitch, clip=args.clip, band=args.band,
            keep_groove_walls=args.keep_groove_walls, recentre_reference=args.recentre_reference,
        )
        if result["recentre_offset"]:
            recentred[job] = result["recentre_offset"]
        field_rows.append(result["field_metrics"])
        block_rows.append(result["block_per_job"])
        block_error_rows.extend(result["block_errors"])
        fm = result["field_metrics"]
        print(f"  {job}: contact MAE={fm['contact_mae_mpa']:.5f} MPa, "
              f"footprint IoU={fm['footprint_iou']:.5f}, area APE={fm['ape_area_mm2_pct']:.3f}%", flush=True)

    summary = summarize_evaluation(field_rows, block_rows, block_error_rows)
    write_csv(output_dir / "field_metrics.csv", field_rows)
    write_csv(output_dir / "per_job_errors.csv", block_rows)
    write_csv(output_dir / "block_errors.csv", block_error_rows)

    meta = dict(
        model=args.model, checkpoints=str(args.checkpoints), device=str(device),
        n_jobs=len(field_rows), ensemble_size=len(nets),
        pitch_mm=args.pitch, clip_mpa=args.clip, contact_band_mm=args.band,
        groove_wall_contact="kept" if args.keep_groove_walls else "dropped",
        recentred_reference_jobs=sorted(recentred),
        recentred_reference_offsets_mm=recentred,
        seconds=round(time.perf_counter() - started, 3),
    )
    write_json(output_dir / "summary.json", {"meta": meta, "summary": summary})
    f = summary["field"]
    keys = [key for key in ("contact_mae_mpa", "contact_rmse_mpa", "relative_l2", "node_iou",
                            "footprint_iou", "ape_area_mm2_pct", "abs_length_mm", "abs_width_mm",
                            "force_ape_pct") if key in f]
    print("Mean " + ", ".join(f"{key}={f[key]['mean']:.5g}" for key in keys))
    print(f"Wrote metrics and summary.json to {output_dir}")


if __name__ == "__main__":
    main()
