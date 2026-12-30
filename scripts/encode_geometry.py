#!/usr/bin/env python
"""Encode a ``tire-section-1`` geometry JSON into the canonical MRSM (v8) arrays.

The encoder runs contour regularisation, Gmsh triangular remeshing, tread
resampling and section-graph construction (``common.remesh.build``). Geometry JSON
contains no FE truth field; ``--check-npz`` verifies that all encoded arrays match
the distributed MRSM example NPZ.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from common.remesh import SCHEMA, build

OPTIONAL_REFERENCE_KEYS = {"truth"}


def compare_arrays(encoded, reference_path, atol=1e-6):
    errors = []
    with np.load(reference_path) as handle:
        reference = {key: handle[key] for key in handle.files}
    for key, value in encoded.items():
        if key not in reference:
            errors.append(f"{key}: missing from reference NPZ")
            continue
        other = reference[key]
        if value.shape != other.shape:
            errors.append(f"{key}: shape {value.shape} != {other.shape}")
            continue
        if value.dtype.kind in "biufc":
            if not np.allclose(value.astype("f8"), other.astype("f8"), rtol=0, atol=atol):
                diff = float(np.max(np.abs(value.astype("f8") - other.astype("f8"))))
                errors.append(f"{key}: max abs diff {diff:.3g} > {atol}")
        elif not np.array_equal(value, other):
            errors.append(f"{key}: values differ")
    missing = sorted(set(reference) - set(encoded) - OPTIONAL_REFERENCE_KEYS)
    if missing:
        errors.append(f"reference keys not produced from geometry alone: {missing}")
    return errors, sorted(set(reference) - set(encoded))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("geometry", type=Path, help="Geometry JSON with schema tire-section-1")
    parser.add_argument("--output", type=Path, default=None, help="Output NPZ (default: outputs/encoded/<stem>.npz)")
    parser.add_argument("--check-npz", type=Path, default=None, help="Optional distributed MRSM NPZ to compare against")
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()

    geometry = json.loads(args.geometry.read_text(encoding="utf-8-sig"))
    if geometry.get("schema") != SCHEMA:
        raise SystemExit(f"Expected geometry schema {SCHEMA!r}, got {geometry.get('schema')!r}")
    data, mesh = build(geometry)
    encoded = {**data, **mesh.arrays()}
    output = args.output if args.output else ROOT / "outputs" / "encoded" / f"{args.geometry.stem.split('.')[0]}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **encoded)
    print(f"Encoded {args.geometry.name} -> {output}")
    print(f"  triangles={len(encoded['triangles'])}, parts={len(encoded['part_names'])}, "
          f"tread_nodes={len(encoded['profile'])}, angle_stations={len(encoded['angle'])}")
    print("  quality: " + ", ".join(f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}"
                                    for key, value in mesh.quality.items()
                                    if key in ("triangles", "rows", "mean_mm", "cv", "growth", "chord_mm")))
    if args.check_npz:
        errors, ignored = compare_arrays(encoded, args.check_npz, atol=args.atol)
        if ignored:
            print(f"  reference-only keys (labels, expected): {', '.join(ignored)}")
        if errors:
            for error in errors:
                print(f"  MISMATCH: {error}", file=sys.stderr)
            raise SystemExit(1)
        print(f"  PASS: every encoded array matches {args.check_npz.name} within atol={args.atol:g}")


if __name__ == "__main__":
    main()
