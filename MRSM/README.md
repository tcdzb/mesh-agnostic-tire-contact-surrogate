# MRSM — Meshless Remesh Surrogate Model

**Paper name:** MRSM  
**Internal version:** v8  
**Original architecture class / checkpoint string:** `TriangleNet`  
**Paper definition:** canonical triangular remeshed section graph + `TriangleNet` (no FE mesh at inference).

MRSM operates on a canonical triangular remeshing of the tire cross-section instead of the original FE mesh. A `tire-section-1` geometry description (material loops, ply paths, tread path, rim and load) is regularised, triangulated with Gmsh, resampled along the tread, and encoded into the same 67-dimensional tread descriptor set and 24-channel multi-scale section graph used by the paper. The architecture has width 96, 4 diffusion hops, 64 region tokens and the same parameter count as MCSM. No part-identity or role one-hot encoding is used.

## Configuration

[config.json](config.json) records the model configuration:

```json
{
  "architecture": "TriangleNet",
  "channels": 67,
  "width": 96,
  "graph_channels": 24,
  "hops": 4
}
```

`MRSM/model.py` re-exports the original `TriangleNet` implementation from [common/model.py](../common/model.py) under the paper name `MRSM`; checkpoint files still store the original architecture string `"TriangleNet"` so locally trained v8 weights load unchanged.

## Encoding path (canonical triangular mesh)

The MRSM encoding is implemented in [common/remesh.py](../common/remesh.py), [common/section.py](../common/section.py), and [common/model.py](../common/model.py):

1. A `tire-section-1` geometry JSON stores the shared 2D point table (`points`, `[y, r]` in mm), tread (`tread`) and inner (`inner`) point-index paths, material regions (`materials`: `law`, `parameters`, closed `loops` of point indices), plies/cords (`plies`: `law`, `parameters`, `layer = [angle, spacing, offset]`, `paths` polylines), rim (`[rim_radius, rim_half_width]`), `pressure_bar`, `load_n`, and registration fields (`repair_mm`, `overlap_mm2`, `liner_snap_mm`, `union_areas`).
2. `common.remesh.build(geometry)` regularises material loops, generates a conforming triangular mesh with Gmsh, resamples the tread path, and builds the canonical section graph. It returns `(data, mesh)`; `mesh.arrays()` provides `section_y_r`, `tread_index`, `part_names`, `triangles`, `triangles_part`, `cords`, `cords_part`.
3. `common.model.network_inputs(data)` builds the 67-dimensional tread descriptors and wraps the 24-channel/49-token section graph into the model inputs.

The distributed MRSM `.npz` files contain the encoded canonical section and labels (`truth`) produced from the raw FE simulation. The accompanying `*.geometry.json` files contain the exact `tire-section-1` geometry used by the encoder; they contain no FE labels. The geometry JSON round-trips exactly to all 24 geometry-derived arrays of the distributed NPZ (only `truth` is absent from geometry-only encoding).

### Encode a geometry JSON

```bash
python scripts/encode_geometry.py MRSM/examples/job-2214.geometry.json \
  --output outputs/job-2214_encoded.npz \
  --check-npz MRSM/examples/job-2214.npz
```

Expected output:

```text
Encoded job-2214.geometry.json -> outputs/job-2214_encoded.npz
  triangles=8436, parts=19, tread_nodes=231, angle_stations=136
  ...
  reference-only keys (labels, expected): truth
  PASS: every encoded array matches job-2214.npz within atol=1e-06
```

The encoded geometry-only NPZ is directly accepted by MRSM inference (`run_inference.py --model MRSM`); it has no `truth`, so evaluation requires the distributed `MRSM/examples/job-*.npz` files (or another labelled case).

## Rare examples

Each example is from the 140-case validation split (never used to train the validation-split reference models). `manifest.csv` records geometry, mesh and reference metric details.

| Job | Rare trait | Outer diameter (mm) | Section width (mm) | Inflation (bar) | Vertical load (N) | Section points | Triangles | Tread nodes | Angle stations | Truth shape |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `job-2214` | single-block topology; small passenger tire | 835.0 | 302.98 | 5.0 | 22,563 | 4,921 | 8,436 | 231 | 136 | `(231, 136, 4)` |
| `job-2223` | tall large truck tire; tallest representative section | 1117.93 | 310.0 | 9.3 | 39,240 | 6,134 | 10,280 | 273 | 136 | `(273, 136, 4)` |
| `job-2665` | reverse-crown section; worst validation case of MRSM | 1061.50 | 303.02 | 9.0 | 24,525 | 5,492 | 9,042 | 293 | 136 | `(293, 136, 4)` |

Reference metrics for the three MRSM examples, using the original validation-split ensemble (seeds 42/73/101, trained on the 559 training cases only):

| Job | Contact MAE (MPa) | Contact RMSE (MPa) | Footprint IoU | Footprint area APE (%) | Peak difference (MPa) | Force APE (%) |
|---|---:|---:|---:|---:|---:|---:|
| `job-2214` | 0.021014 | 0.030982 | 0.982960 | 1.1238 | 0.022699 | 2.4151 |
| `job-2223` | 0.044435 | 0.074995 | 0.975397 | 1.2602 | 0.451717 | 0.5013 |
| `job-2665` | 0.158050 | 0.199145 | 0.784474 | 5.5783 | 0.096474 | 14.8162 |

(Values are rounded for display; exact figures are in the evaluation CSV/summary and the manifest records the primary metrics.)

## Run

```bash
# No-weight data-contract, geometry round-trip and forward-pass check (includes MRSM examples)
python scripts/verify_examples.py

# Run with local v8/TriangleNet checkpoints (directory with design-*.pt, or a single .pt)
python scripts/run_inference.py --model MRSM --checkpoints /path/to/mrsm_checkpoints \
  --output outputs/mrsm_predictions
python scripts/evaluate_examples.py --model MRSM --checkpoints /path/to/mrsm_checkpoints \
  --output outputs/mrsm_eval
```

The loader checks that every checkpoint has architecture `TriangleNet` and expects inputs containing `mesh_s`. Passing MCSM/mixed-mesh inputs to MRSM raises a `ValueError` describing the required mesh format. Trained weights are not distributed; see the top-level [README](../README.md) for the weight policy and evaluation protocol.
