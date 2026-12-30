#!/usr/bin/env python
"""Run MCSM or MRSM ensemble inference on example NPZ files and save predicted fields.

Weights are not distributed with this repository. Pass a local checkpoint directory
(``design-*.pt``) or a single ``.pt`` checkpoint trained with the corresponding
MCSM/MRSM configuration.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from common.evaluation import write_json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=str.upper, choices=("MCSM", "MRSM"))
    parser.add_argument("--data", default=None, help="NPZ file or directory (default: <MODEL>/examples)")
    parser.add_argument("--checkpoints", required=True, help="Local checkpoint directory with design-*.pt or one .pt file")
    parser.add_argument("--output", default=None, help="Output directory (default: outputs/inference_<MODEL>)")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    data_path = Path(args.data) if args.data else MODEL_DIR[args.model] / "examples"
    output_dir = Path(args.output) if args.output else ROOT / "outputs" / f"inference_{args.model}"
    output_dir.mkdir(parents=True, exist_ok=True)

    nets = load_ensemble(args.checkpoints, args.model)
    print(f"{args.model}: {len(nets)} checkpoint(s) from {args.checkpoints}; device={device}", flush=True)

    records = []
    for source in input_files(data_path):
        started = time.perf_counter()
        with np.load(source) as handle:
            data = {key: handle[key] for key in handle.files}
        data.pop("truth", None)
        prediction = predict(data, nets, device=device)
        target = output_dir / f"{source.stem}_prediction.npz"
        np.savez_compressed(target, prediction=prediction.astype("f8"))
        record = dict(
            job=source.stem,
            input=str(source),
            output=str(target),
            shape=list(prediction.shape),
            pressure_min_mpa=float(prediction[..., 0].min()),
            pressure_max_mpa=float(prediction[..., 0].max()),
            finite=bool(np.isfinite(prediction).all()),
            seconds=round(time.perf_counter() - started, 3),
        )
        records.append(record)
        print(f"  {source.name}: prediction {prediction.shape}, "
              f"peak={record['pressure_max_mpa']:.4g} MPa, {record['seconds']:.2f} s -> {target.name}")

    report = dict(model=args.model, checkpoints=str(args.checkpoints), device=str(device),
                  ensemble_size=len(nets), outputs=records)
    write_json(output_dir / "inference_summary.json", report)
    print(f"Saved {len(records)} predictions and inference_summary.json to {output_dir}")


if __name__ == "__main__":
    main()
