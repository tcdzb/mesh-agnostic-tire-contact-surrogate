# Released rare examples

Three unusual cases from the 140-case validation split are released in both model representations (same physical tire and load case, different section encoding):

| Job | Why it is rare | Key geometry / load |
|---|---|---|
| `job-2214` | **Single-block topology** (part of the 63-case single-block subset: 54 training + 9 validation); a small passenger tire with a simple contact pattern | OD 835.0 mm, section width 302.98 mm, 5.0 bar, 22,563 N, 19 material/ply section parts in MRSM |
| `job-2223` | **Tall large truck tire**; the tallest of the six representative unseen sections, with a large aspect ratio and a peak-pressure/area error challenge for the canonical model | OD 1117.93 mm, section width 310.0 mm, 9.3 bar, 39,240 N, 25 section parts |
| `job-2665` | **Reverse-crown section**; all 9 reverse-crown cases in the study are in validation and this is the worst validation case of MRSM. It exposes the known failure mode where adjacent ribs merge/elongate in the predicted footprint | OD 1061.50 mm, section width 303.02 mm, 9.0 bar, 24,525 N, 26 section parts |

The three cases are deliberately not the common high-volume truck tire configurations that dominate the dataset. They test reverse-crown geometry, single-block topology and a tall large section respectively, and are paired across the two section representations so that MCSM and MRSM can be compared on identical physical cases.

## Files per case

| Case | MCSM (mixed mesh, internal v7) | MRSM (triangular mesh, internal v8) |
|---|---|---|
| `job-2214` | `MCSM/examples/job-2214.npz` | `MRSM/examples/job-2214.npz`, `MRSM/examples/job-2214.geometry.json` |
| `job-2223` | `MCSM/examples/job-2223.npz` | `MRSM/examples/job-2223.npz`, `MRSM/examples/job-2223.geometry.json` |
| `job-2665` | `MCSM/examples/job-2665.npz` | `MRSM/examples/job-2665.npz`, `MRSM/examples/job-2665.geometry.json` |

Original raw FE data for these cases are mixed hexahedral/wedge solid meshes with rebar line elements; the raw VTU files are several tens of MB each and are not included. The VTK cell counts (cell type 12 hexahedron, 13 wedge, 9 line) are recorded in `MCSM/examples/manifest.csv`. MRSM examples contain the canonical triangular remesh (`triangles`) derived from the same geometry, plus the `tire-section-1` geometry JSON.

## Dimensions and shapes

| Case | MCSM profile nodes | MCSM angles | MCSM truth shape | MRSM section points | MRSM triangles | MRSM tread nodes | MRSM angles | MRSM truth shape |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `job-2214` | 57 | 90 | `(57, 90, 4)` | 4,921 | 8,436 | 231 | 136 | `(231, 136, 4)` |
| `job-2223` | 89 | 90 | `(89, 90, 4)` | 6,134 | 10,280 | 273 | 136 | `(273, 136, 4)` |
| `job-2665` | 145 | 120 | `(145, 120, 4)` | 5,492 | 9,042 | 293 | 136 | `(293, 136, 4)` |

MCSM keeps the original FE surface nodes and angular stations; MRSM uses the canonical 136-station angular grid (5° spacing outside the contact zone and 1° spacing inside `[-40°, 40°]`) and the Gmsh-regularised tread nodes.

## Reference metrics

Reference values were produced with the original validation-split ensembles (seeds 42/73/101, trained on the 559 training cases only; these validation cases are unseen), using the default paper evaluation protocol in `scripts/evaluate_examples.py`: contact threshold 0.1 MPa, 0.5 mm footprint raster pitch, groove-wall contact removed, reference recentred when needed. CPU/GPU reduction differences are at the `1e-6` level for most values.

### MCSM (`SectionNet`, internal v7 validation ensemble)

| Job | Contact MAE (MPa) | Contact RMSE (MPa) | Relative L2 | Node IoU | Footprint IoU | Area APE (%) | Length MAE (mm) | Width MAE (mm) | Force APE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `job-2214` | 0.025689 | 0.041752 | 0.084122 | 0.992075 | 0.982112 | 0.7756 | 6.500 | 0.000 | 0.6275 |
| `job-2223` | 0.023873 | 0.034682 | 0.044057 | 0.986353 | 0.981663 | 0.6673 | 1.000 | 0.000 | 2.0355 |
| `job-2665` | 0.317248 | 0.361497 | 0.545461 | 0.513388 | 0.581767 | 33.2719 | 321.000 | 4.000 | 43.2873 |

### MRSM (`TriangleNet`, internal v8 validation ensemble)

| Job | Contact MAE (MPa) | Contact RMSE (MPa) | Relative L2 | Node IoU | Footprint IoU | Area APE (%) | Length MAE (mm) | Width MAE (mm) | Force APE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `job-2214` | 0.021014 | 0.030982 | 0.064232 | 0.992886 | 0.982960 | 1.1238 | 5.000 | 0.000 | 2.4151 |
| `job-2223` | 0.044435 | 0.074995 | 0.099020 | 0.958555 | 0.975397 | 1.2602 | 0.500 | 1.000 | 0.5013 |
| `job-2665` | 0.158050 | 0.199145 | 0.323905 | 0.775621 | 0.784474 | 5.5783 | 324.000 | 4.500 | 14.8162 |

The manifests record the primary case-level reference metrics; full field and block tables are produced by `scripts/evaluate_examples.py`. On `job-2665`, MCSM has `blocks_match = false` (predicted merged/extra rib structure) while MRSM matches the reference block structure; this is the reverse-crown failure case discussed in the manuscript.

## Reproducing the geometry round-trip

```bash
for job in 2214 2223 2665; do
  python scripts/encode_geometry.py MRSM/examples/job-${job}.geometry.json \
    --output outputs/job-${job}_encoded.npz \
    --check-npz MRSM/examples/job-${job}.npz
done
```

Each command re-runs the canonical remeshing/graph encoder from the geometry JSON and checks all 24 encoded arrays against the distributed MRSM NPZ; only the FE-derived `truth` array is absent.
