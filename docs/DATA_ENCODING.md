# Data encoding

This document describes how a tire cross-section, its materials and the operating condition are encoded for MCSM (internal v7) and MRSM (internal v8). The code is preserved from the original implementation in `common/` with package-relative imports; numeric definitions and model behaviour are unchanged.

## 1. `tire-section-1` geometry schema

A geometry JSON describes one tire section in the meridian `(y, r)` plane (mm):

| Field | Meaning |
|---|---|
| `schema` | Must be `"tire-section-1"` |
| `points` | Shared table of `[y, r]` coordinates (mm); other fields index into it |
| `tread` | Ordered point indices along the tread boundary polyline |
| `inner` | Ordered point indices along the inner-liner boundary polyline |
| `materials` | Map `name -> {law, parameters, loops}`; each loop is a closed ring of point indices bounding one material region |
| `plies` | Map `name -> {law, parameters, layer, paths}`; `layer = [angle, spacing, offset]`; `paths` are `[y, r]` polylines of embedded cords |
| `rim` | `[rim_radius, rim_half_width]` (mm) |
| `pressure_bar` | Inflation pressure in bar (model input converts to MPa via `/10`) |
| `load_n` | Vertical load in N |
| `repair_mm`, `overlap_mm2`, `liner_snap_mm` | Optional tolerances/diagnostics recorded by the FE contour export |
| `union_areas` | Optional area of each material region for drift checking |

Material laws are `"HYPERELASTIC"` (three parameters `c10, c01, d1`), `"ELASTIC"` (`E, nu`) or `"RAWDATA"` (stress–strain table for plies). The three released geometry JSON files are `MRSM/examples/job-{2214,2223,2665}.geometry.json`.

`common.mesh.read_case(folder, labels=True, graph=True, contours=True)` produces the same geometry dictionary from a raw FEA VTU folder; `common.deck.read_deck(path, graph=..., contours=...)` provides it for expanded sector-numbered Abaqus INP decks.

## 2. Two section representations

| | MCSM (v7) | MRSM (v8) |
|---|---|---|
| Section mesh | Original mixed hexahedral/wedge FE solid mesh with rebar lines | Canonical triangular mesh generated from `tire-section-1` by `common/remesh.py` |
| Encoder entry point | `common.mesh.read_case(..., labels=True, graph=True)` + `common.section.section_graph` | `common.remesh.build(geometry)` or `common.remesh.from_source(source)` |
| Required cache marker | No `mesh_s` key | `mesh_s` key present, plus `triangles`, `section_y_r`, etc. |
| Tread-node count | Variable (original FE tread nodes, e.g. 57/89/145) | Regularised/resampled tread nodes (e.g. 231/273/293) |
| Angular stations in released examples | 90 or 120 (original FE stations) | 136 (`TRAIN_DEGREES`: 5° outside the contact zone, 1° inside `[-40°, 40°]`) |
| Architecture class | `SectionNet` (`MCSM`) | `TriangleNet` (`MRSM`) |

### MRSM remeshing parameters

`common/remesh.py` defines `SCHEMA = "tire-section-1"`, `SURFACE_MM = 1.2` (tread surface target), `BULK_MM = 3.5` (bulk target), `CHORD_MM = 0.08` (max chord error), `CORNER_DEG = 25`, `MAX_GROWTH = 2.1`, `MAX_CV = 0.30`, and `TRAIN_DEGREES` (136 angular stations). `build(geometry)` performs contour regularisation, area-preserving loop repair for tiny overlaps, Gmsh triangulation, tread resampling, quality checks, material/ply graph construction and returns `(data, mesh)`. `mesh.arrays()` supplies `section_y_r`, `tread_index`, `part_names`, `triangles`, `triangles_part`, `cords`, `cords_part`.

`remesh.prediction_input(source)` accepts a geometry `.json`, an `.inp` deck or a raw VTU folder and returns `(data, mesh, geometry, raw, overlap)`; `remesh.from_source(source)` builds the canonical data and transfers FE labels to the canonical fields if `truth` is present. For the released examples, geometry-only encoding reproduces all 24 geometry-derived arrays of the distributed MRSM NPZ exactly to float tolerance; only `truth` comes from the FE simulation.

## 3. Tread descriptor features

`common.model.features(data)` builds the 67-dimensional tread descriptor vector per tread node used by both MCSM and MRSM:

| Feature group | Channels | Content |
|---|---:|---|
| `position_thickness_arc` | 6 | Normalised lateral position/distance, thickness under the tread, radius deficit, meridian arc coordinate |
| `local_shape_groove` | 5 | Local tangent turn, log spacing, curvature-normalised turn, two chord-based groove-gap indicators |
| `ply_band` | 6 | Smooth indicator of each of the six ply/cord slots |
| `envelope_height` | 3 | Local envelope heights at spans 1, 12 and 60 mm |
| `adjacent_edges` | 24 | Edge lengths, components and multi-step look-ahead along both neighbouring meridian directions |
| `load` | 4 | Inflation pressure, nominal load-patch length and load ratios |
| `global_geometry` | 7 | Radius, half-width, width ratio, net tread width, rim relation and inner radius |
| `section_and_material` | 6 | Inner-radius/range geometry plus four rubber stiffness controls |
| `envelope_folded` | 6 | Six folded global envelope values |
| **Total** | **67** | |

`network_inputs(data)` returns:

- `x`: `torch.float32` tensor `(N_t, 67)` — tread descriptors;
- `adjacent`: `(N_t, 2)` int64 neighbour indices along the tread meridian;
- `section`: a `Section` named tuple `(local, tokens, adjacency, region)`.

## 4. Section graph encoding

`common.section.section_graph(section, path, blocks)` builds a multi-scale graph over the cross-section nodes (shared FE/remesh section coordinates):

1. **Node features (24 channels).** Each block contributes `material_code`: 2 structural flags (`is_cord`, `stiff_solid`), 3 hyperelastic parameters, 2 elastic parameters, 5 cord/ply descriptors and 5 stress–strain samples (17 channels). After node averaging, the encoder appends 7 geometric/topology features (three meridian tangent components, normalized lateral coordinate and its absolute value, depth and `log1p(degree)`), giving 24 channels. No part-name or role one-hot features are generated or stored.
2. **Propagation graph.** Solid cells are connected along their element edges; embedded cords connect to their nearest solid hosts by inverse-distance weights (top-3), without joining across tread grooves. The transition matrix is symmetrically normalised.
3. **Multi-hop features.** `graph_local` stores `[S^0 x, S^2 x, S^8 x, S^24 x]` at the tread nodes, shape `(N_t, 4, 24)`.
4. **64-region tokens.** Nodes are partitioned into 4 depth bands × 16 lateral bins. `graph_tokens` has shape `(64, 49)`: pooled node features (24), pooled propagated messages (24), and `log1p(node count)` (1). `graph_adj` is the normalised `64 × 64` coarse adjacency; `graph_region` maps each tread node to its region.

`MATERIAL_NAMES` and `material_name()` in `common/section.py` only normalise and validate input material/ply names during encoding; they are not model inputs.

## 5. Labels, outputs and evaluation inputs

The `truth` array has shape `(N_t, N_angle, 4)` with channels `[contact pressure (MPa), ux, uy, uz displacement (mm)]` in the original physical frame. The prediction returned by inference has the same shape and layout. MCSM uses the original FE angular stations and tread nodes; MRSM uses its regularised tread nodes and 136 canonical angles; `truth` for MRSM is transferred from the source FE solution onto the canonical representation by `remesh.from_source` (`transfer` along the profile plus periodic angular interpolation).

Evaluation needs `profile`, `angle`, `profile`-length arrays (`inner`, `graph_*` for inference) and `truth`. For footprint analysis it uses the projected displacement field and suppresses groove-wall nodes by default. See the top-level README for the full metric protocol.

## 6. Minimal encoding examples

```python
import json
import numpy as np
from pathlib import Path

from common.remesh import build
from common.model import network_inputs

geometry = json.loads(Path("MRSM/examples/job-2214.geometry.json").read_text())
data, mesh = build(geometry)
encoded = {**data, **mesh.arrays()}        # geometry-derived MRSM arrays
np.savez_compressed("job-2214_reencoded.npz", **encoded)

with np.load("MRSM/examples/job-2214.npz") as handle:
    with_truth = {key: handle[key] for key in handle.files}
with_truth.pop("truth")
x, adjacent, section = network_inputs(with_truth)
print(x.shape, section.local.shape, section.tokens.shape)
# torch.Size([231, 67]) torch.Size([231, 4, 24]) torch.Size([1, 64, 49])
```

Raw MCSM cache encoding follows the same pattern with `common.mesh.read_case` and `common.section.section_graph`; raw files are not distributed.

## 7. Batch encoding from raw FEA folders

The original batch encoders are preserved as module CLIs and expect a root directory containing `job-*` folders, each with the raw FEA VTU/rim/metadata layout (not included in this repository):

```bash
# MCSM (v7) raw mixed-mesh cache: reads each VTU with labels=True, graph=True
python -m common.mesh /path/to/raw_vtu_root outputs/mcsm_raw --graph --workers 4

# MRSM (v8) canonical triangular cache: contour export -> remesh -> graph -> truth transfer
python -m common.remesh /path/to/raw_vtu_root outputs/mrsm_raw --workers 4
```

`common.deck.read_deck(path, graph=..., contours=...)` reads expanded sector-numbered Abaqus INP decks for the same encoding path. For a single source, `common.remesh.prediction_input(source)` / `common.remesh.from_source(source)` accept a `tire-section-1` JSON, an `.inp` deck or a raw VTU folder and return the canonical MRSM data and `TriMesh`.
