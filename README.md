# Mesh-Agnostic Tire Contact Surrogate

Reference implementation, data encoding, inference/evaluation pipeline, and three paired rare examples for the manuscript:

> **A mesh-agnostic geometry–material–load conditioned graph surrogate for tire static contact pressure and footprint**  
> Xiaoming Li, Zhuangzhi Niu, Jian He, Jing Wang, Yingquan Hao  
> *Computer Methods in Applied Mechanics and Engineering* (submitted, 2026)

The surrogate predicts the static tire–road contact pressure field and 3D displacement field directly from a tire cross-section, its material/ply layout and the inflation/load condition. Two model families from the paper are provided under their paper names:

| Paper name | Internal version | Architecture class / checkpoint string | Section representation | Input example files |
|---|---|---|---|---|
| **MCSM** — Mesh-Conditioned Surrogate Model | v7 | `SectionNet` | Original mixed-mesh FE section graph (hexahedral/wedge solid mesh + rebar lines; no remeshing) | `MCSM/examples/*.npz` |
| **MRSM** — Meshless Remesh Surrogate Model | v8 | `TriangleNet` | Canonical triangular remeshed section built from `tire-section-1` geometry | `MRSM/examples/*.npz` and `*.geometry.json` |

Both model families use the same 67-dimensional tread descriptor set, 24-channel section-graph features, 4 diffusion hops, 64-region graph tokens, and width 96. No part-identity or role one-hot encoding is used. See [docs/DATA_ENCODING.md](docs/DATA_ENCODING.md) for the full encoding logic.

## What is in this repository

- **Model structure** — original architectures in [common/model.py](common/model.py) (`SectionNet`/`MCSM` and `TriangleNet`/`MRSM`) with paper-named entry points in [MCSM/model.py](MCSM/model.py) and [MRSM/model.py](MRSM/model.py).
- **Inference and evaluation** — mesh-format-aware ensemble inference, field metrics, footprint/block metrics, and the exact evaluation protocol used in the paper.
- **Data encoding** — raw FE/INP/geometry readers, material-role graph encoding, canonical triangular remeshing, and feature extraction.
- **Paired rare examples** — three uncommon validation cases in both representations: `job-2665` (reverse-crown, MRSM's worst validation case), `job-2214` (single-block small tire), and `job-2223` (tall large truck tire). MRSM also includes the three `tire-section-1` geometry JSON files.

### Not included in this repository

- **Trained weights.** Checkpoints are proprietary and are not distributed. All scripts accept a local checkpoint directory (or a single `.pt` checkpoint) trained with the corresponding configuration. `*.pt` files are ignored by [.gitignore](.gitignore).
- **Full dataset and raw FEA files.** The 721-case study dataset, raw VTU meshes, Abaqus INP decks with full sector geometry, and FE solver results are not included. Only the three small example pairs and their geometry JSON encodings are released.

## Repository layout

```text
mesh-agnostic-tire-contact-surrogate/
├── README.md
├── LICENSE                       # PolyForm Noncommercial License 1.0.0 (no commercial use)
├── CITATION.cff
├── requirements.txt
├── common/
│   ├── model.py                  # SectionNet (MCSM/v7), TriangleNet (MRSM/v8), 67-d features, input encoding
│   ├── mesh.py                   # raw FEA VTU reader -> profile/section graph/geometry
│   ├── deck.py                   # expanded sector-numbered Abaqus INP reader
│   ├── section.py                # 24-channel section graph, material encoding, 64-region tokens
│   ├── remesh.py                 # tire-section-1 -> canonical triangular MRSM section + graph
│   ├── footprint.py              # projected footprint rasterisation, recentring, footprint dimensions
│   ├── estimator.py              # block-level contact analysis (chord, mean pressure)
│   ├── block_metrics.py          # block/chord/area summaries
│   ├── field_metrics.py          # nodal-field and footprint metrics
│   ├── evaluation.py             # shared evaluation protocol and JSON helpers
│   └── inference.py              # checkpoint loading and device-aware ensemble prediction
├── MCSM/                         # paper name for internal v7
│   ├── README.md                 # model definition, examples, encoding and reference metrics
│   ├── config.json
│   ├── model.py
│   └── examples/
│       ├── manifest.csv
│       └── job-{2214,2223,2665}.npz
├── MRSM/                         # paper name for internal v8
│   ├── README.md
│   ├── config.json
│   ├── model.py
│   └── examples/
│       ├── manifest.csv
│       ├── job-{2214,2223,2665}.npz
│       └── job-{2214,2223,2665}.geometry.json
├── scripts/
│   ├── verify_examples.py        # no-weight smoke test: encoding round-trip, data contract, forward pass
│   ├── encode_geometry.py        # tire-section-1 JSON -> canonical MRSM NPZ (with optional check)
│   ├── run_inference.py          # run a local MCSM/MRSM ensemble on NPZ inputs
│   └── evaluate_examples.py      # field + block evaluation and summary tables
└── docs/
    ├── DATA_ENCODING.md          # data schema, 67-d descriptors, graph encoding, remeshing
    └── EXAMPLES.md               # rare-case descriptions and reference metrics
```

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.14.5, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, VTK 9.7.3, PyTorch 2.14.1, Gmsh 4.15.2 and Shapely 2.1.2. Gmsh is only needed for MRSM encoding/remeshing; VTK is only needed for raw FEA VTU reading.

## Quick start without weights

Run the built-in verification (about 1–5 seconds; no checkpoints required):

```bash
python scripts/verify_examples.py
```

It performs three checks:

1. Re-encodes each `MRSM/examples/*.geometry.json` through Gmsh/remeshing and verifies all 24 geometry-derived arrays match the distributed MRSM NPZ within `1e-6` (only the FE label array `truth` is absent from geometry-only encoding).
2. Checks the input contract and 67-d/24-channel encoding for all six examples, runs a deterministic untrained forward pass for MCSM and MRSM, and verifies that each model rejects the other mesh format with a clear error.
3. Optionally loads local checkpoints when `--checkpoints-mcsm` and/or `--checkpoints-mrsm` are supplied, runs the evaluation pipeline, and reports metrics.

Encode a geometry JSON to a canonical MRSM NPZ and verify it against the distributed example:

```bash
python scripts/encode_geometry.py MRSM/examples/job-2214.geometry.json \
  --output outputs/job-2214_encoded.npz \
  --check-npz MRSM/examples/job-2214.npz
```

## Inference and evaluation with local weights

Weights are not included. Put local checkpoints in a directory using the original naming convention (`design-42.pt`, `design-73.pt`, `design-101.pt`), or pass a single `.pt` file, and select the matching paper model:

```bash
# MCSM (internal v7, SectionNet checkpoints)
python scripts/run_inference.py --model MCSM --checkpoints /path/to/mcsm_checkpoints \
  --output outputs/mcsm_predictions
python scripts/evaluate_examples.py --model MCSM --checkpoints /path/to/mcsm_checkpoints \
  --output outputs/mcsm_eval

# MRSM (internal v8, TriangleNet checkpoints)
python scripts/run_inference.py --model MRSM --checkpoints /path/to/mrsm_checkpoints \
  --output outputs/mrsm_predictions
python scripts/evaluate_examples.py --model MRSM --checkpoints /path/to/mrsm_checkpoints \
  --output outputs/mrsm_eval
```

`--data` defaults to `MCSM/examples` or `MRSM/examples` and accepts a single `.npz` file or a directory of `.npz` files. `--device` accepts `auto` (default), `cpu`, or `cuda`. Inference writes `<job>_prediction.npz` containing a `prediction` array of shape `(tread_nodes, angle_stations, 4)` with channels `[pressure (MPa), ux, uy, uz displacement (mm)]` in the original physical frame. Evaluation writes `field_metrics.csv`, `per_job_errors.csv`, `block_errors.csv`, and `summary.json`.

### Expected metrics on the three released examples

The numbers below were produced with the original **validation-split** ensembles (seeds 42/73/101 trained on the 559 training cases only, so these 140 validation cases are unseen), using the default evaluation protocol. They are reference values for the released examples, not results from retraining on the full data. Exact values in the tables are also recorded in [MCSM/examples/manifest.csv](MCSM/examples/manifest.csv) and [MRSM/examples/manifest.csv](MRSM/examples/manifest.csv).

| Case | Rare trait | MCSM contact MAE (MPa) | MCSM footprint IoU | MCSM area APE (%) | MRSM contact MAE (MPa) | MRSM footprint IoU | MRSM area APE (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `job-2214` | single-block small tire | 0.0257 | 0.9821 | 0.776 | 0.0210 | 0.9830 | 1.124 |
| `job-2223` | tall large truck tire | 0.0239 | 0.9817 | 0.667 | 0.0444 | 0.9754 | 1.260 |
| `job-2665` | reverse-crown, worst validation case | 0.3172 | 0.5818 | 33.272 | 0.1581 | 0.7845 | 5.578 |

CPU and GPU floating-point reductions can differ by tiny amounts (observed ~`1e-6` in individual metric values); see [docs/EXAMPLES.md](docs/EXAMPLES.md) for full case descriptions and geometry properties.

## Evaluation protocol

The shared evaluation code follows the manuscript:

- **Field metrics:** contact-pressure MAE/RMSE (MPa) over reference contact nodes (`p >= CLIP`, default `CLIP = 0.1 MPa`), pressure-field relative L2, contact-node IoU, projected-footprint IoU, projected contact-pressure MAE, pressure-integral force APE, peak-pressure difference, displacement MAE, footprint area/length/width errors.
- **Footprint rasterisation:** projected contact triangles rasterised on a common physical lattice at `PITCH = 0.5 mm` per pixel; groove-wall contact nodes are dropped by default (`groove_nodes(data)`), as in the manuscript. Pass `--keep-groove-walls` to retain them.
- **Reference recentring:** a rigid lateral assembly offset of the FE reference is removed when `|median(u_y)| > 1.0 mm` and the removed offset is recorded in `summary.json`.
- **Block metrics:** contact footprint is split into connected contact blocks; left/centre/right blocks are compared for chord length, area-weighted mean pressure and contact-node mean pressure. Jobs whose block count differs between prediction and reference are flagged with `blocks_match = false` and excluded from matched-structure statistics.

Defaults can be overridden with `--pitch`, `--clip`, `--band`, `--keep-groove-walls`, and `--no-recentre-reference`.

## Model summary

Both models consume:

- **Tread descriptors:** `x` of shape `(N_t, 67)` built by `common.model.features()` from geometry, groove shape, ply bands, envelopes, adjacent edges, load and section/material controls. `network_inputs(data)` returns the model-ready tensors.
- **Section graph:** `graph_local` of shape `(N_t, 4, 24)` with 4-hop diffusion features, `graph_tokens` of shape `(64, 49)`, normalized `64 × 64` coarse adjacency, and region assignment for each tread node.
- **Angular query:** contact pressure is decoded at angular stations within `|theta| <= 40°`; displacement is decoded with periodic rotation over all stations.

`SectionNet`/`MCSM` operates on the original FE section cache produced by `common.mesh.read_case(..., labels=True, graph=True, contours=True)` + `common.section.section_graph` (no `mesh_s` key). `TriangleNet`/`MRSM` operates on the canonical remeshed cache produced by `common.remesh.build(geometry)` (contains `mesh_s`, triangular connectivity and resampled tread path). The two models share architecture width, 4 hops, 64 regions and parameter count; see [MCSM/README.md](MCSM/README.md) and [MRSM/README.md](MRSM/README.md).

## License and citation

This repository, including the example data, is released under the **PolyForm Noncommercial License 1.0.0** (SPDX: `PolyForm-Noncommercial-1.0.0`). Commercial use is prohibited; see [LICENSE](LICENSE) for the full terms. For commercial licensing, contact the corresponding author (Yingquan Hao, haoyingquan@sinochem.com).

If you use the code, models or examples, please cite the manuscript. Citation metadata is in [CITATION.cff](CITATION.cff); bibliographic details will be updated upon publication.
