# MCSM — Mesh-Conditioned Surrogate Model

**Paper name:** MCSM  
**Internal version:** v7  
**Original architecture class / checkpoint string:** `SectionNet`  
**Paper definition:** original mixed-mesh FE section graph + `SectionNet` (no remeshing at inference).

MCSM predicts tire–road contact pressure and 3D displacement from the original FE section representation. The original solid mesh is a mixed hexahedral/wedge mesh with rebar line elements; the section graph is built directly from the FE cross-section without generating a new mesh. The model uses 67 tread descriptors, 24 graph channels, 4 diffusion hops, 64 region tokens and width 96. No part-identity or role one-hot encoding is used.

## Configuration

[config.json](config.json) records the model configuration:

```json
{
  "architecture": "SectionNet",
  "channels": 67,
  "width": 96,
  "graph_channels": 24,
  "hops": 4
}
```

`MCSM/model.py` re-exports the original `SectionNet` implementation from [common/model.py](../common/model.py) under the paper name `MCSM`; checkpoint files still store the original architecture string `"SectionNet"` so locally trained v7 weights load unchanged.

## Encoding path (mixed FE mesh)

The original v7 encoding is implemented in [common/mesh.py](../common/mesh.py), [common/section.py](../common/section.py), and [common/model.py](../common/model.py):

1. `common.mesh.read_case(folder, labels=True, graph=True, contours=True)` reads the raw FEA VTU folder and returns the profile, angle stations, pressure/load, layers, rubber/ply data, section graph arrays and truth field (plus the `tire-section-1` geometry dict when `contours=True`).
2. `common.section.section_graph(section, path, blocks)` builds the section graph directly without part-identity features: 4-hop propagation features (`graph_local`, 24 channels), 64 region tokens (`graph_tokens`, 49 channels), coarse adjacency (`graph_adj`, 64×64), per-tread-node region (`graph_region`) and `graph_size`.
3. `common.model.network_inputs(data)` builds the 67-dimensional tread descriptors and wraps the section graph into the model inputs.

The distributed MCSM examples are already encoded `.npz` caches (raw VTU files are large and proprietary, so they are not shipped). For an example file, the keys are:

`profile, angle, pressure, force, rim, half_width, rubber, layers, inner, graph_local, graph_tokens, graph_adj, graph_region, graph_size, graph_rubber, truth`

See [docs/DATA_ENCODING.md](../docs/DATA_ENCODING.md) for feature group definitions, channel meanings and the geometry schema.

## Rare examples

Each example is from the 140-case validation split (never used to train the validation-split reference models). `manifest.csv` records geometry, mesh and reference metric details.

| Job | Rare trait | Outer diameter (mm) | Section width (mm) | Inflation (bar) | Vertical load (N) | Tread nodes | Angle stations | Truth shape |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `job-2214` | single-block topology; small passenger tire | 835.0 | 302.98 | 5.0 | 22,563 | 57 | 90 | `(57, 90, 4)` |
| `job-2223` | tall large truck tire; tallest representative section | 1117.93 | 310.0 | 9.3 | 39,240 | 89 | 90 | `(89, 90, 4)` |
| `job-2665` | reverse-crown section; worst validation case of MRSM | 1061.50 | 303.02 | 9.0 | 24,525 | 145 | 120 | `(145, 120, 4)` |

The original solid FE meshes for these cases are mixed hexahedral/wedge meshes with rebar line elements (VTK cell counts are in the manifest); the 3D solid mesh is not converted to a new triangular mesh for MCSM. The same three cases are also available in the canonical triangular MRSM representation under [MRSM/examples](../MRSM/examples).

Reference metrics for the three MCSM examples, using the original validation-split ensemble (seeds 42/73/101, trained on the 559 training cases only):

| Job | Contact MAE (MPa) | Contact RMSE (MPa) | Footprint IoU | Footprint area APE (%) | Peak difference (MPa) | Force APE (%) |
|---|---:|---:|---:|---:|---:|---:|
| `job-2214` | 0.025689 | 0.041752 | 0.9821 | 0.776 | 0.139486 | 0.6275 |
| `job-2223` | 0.023873 | 0.034682 | 0.9817 | 0.667 | 0.152901 | 2.0355 |
| `job-2665` | 0.317248 | 0.361497 | 0.5818 | 33.272 | 0.085510 | 43.2873 |

(Values are rounded for display; exact figures are in the evaluation CSV/summary and the manifest records the primary metrics.)

## Run

```bash
# No-weight data-contract and forward-pass check (includes MCSM examples)
python scripts/verify_examples.py

# Run with local v7/SectionNet checkpoints (directory with design-*.pt, or a single .pt)
python scripts/run_inference.py --model MCSM --checkpoints /path/to/mcsm_checkpoints \
  --output outputs/mcsm_predictions
python scripts/evaluate_examples.py --model MCSM --checkpoints /path/to/mcsm_checkpoints \
  --output outputs/mcsm_eval
```

The loader checks that every checkpoint has architecture `SectionNet` and expects inputs without `mesh_s`. Passing MRSM/triangular inputs to MCSM raises a `ValueError` describing the required mesh format. Trained weights are not distributed; see the top-level [README](../README.md) for the weight policy and evaluation protocol.
