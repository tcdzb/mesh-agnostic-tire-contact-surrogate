"""Reduce a revolved VTU to the ordered meridian and its circumferential samples."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


VTU = "symmetric_3d_with_cellsets.vtu"
LABELS = ("cpress", "deflction_x", "deflction_y", "deflction_z")
CLIP = 0.1


def _read_grid(path, point_names, cell_names):
    reader = vtkXMLUnstructuredGridReader()
    if not path.is_file() or not reader.CanReadFile(str(path)):
        raise ValueError(f"Cannot read {path}")
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    aliases = []
    for selection, names in [(reader.GetPointDataArraySelection(), point_names),
                             (reader.GetCellDataArraySelection(), cell_names)]:
        selection.DisableAllArrays()
        available = {selection.GetArrayName(i).lower(): selection.GetArrayName(i)
                     for i in range(selection.GetNumberOfArrays())}
        for name in names:
            actual = available.get(name.lower())
            if actual is None and name == "SUR_TIRE":
                actual = available.get("sur_tread")
            if actual is None and names is cell_names:
                from .section import cell_alias
                actual = cell_alias(name.lower(), available, cell_names)
            if not actual:
                raise ValueError(f"{path}: missing {name}")
            selection.EnableArray(actual)
            if actual != name:
                aliases.append((name in point_names, actual, name))
    reader.Update()
    grid = reader.GetOutput()
    if reader.GetErrorCode() or not grid.GetNumberOfCells():
        raise ValueError(f"VTU read failed: {path}")
    for is_point, actual, name in aliases:
        data = grid.GetPointData() if is_point else grid.GetCellData()
        data.GetArray(actual).SetName(name)
    return grid


def _tread_path(grid, mask, section):
    # One sector of solids gives the true exterior edges even in undercut grooves.
    n = len(section)
    cells = grid.GetCells()
    offsets = vtk_to_numpy(cells.GetOffsetsArray())[:-1]
    ids = vtk_to_numpy(cells.GetConnectivityArray())
    types = vtk_to_numpy(grid.GetCellTypes())
    sector = ids[offsets] // n == 1
    edges = []
    for kind, width in [(12, 4), (13, 3)]:
        starts = offsets[sector & (types == kind)]
        nodes = ids[starts[:, None] + np.arange(2 * width)]
        if not np.array_equal(nodes[:, :width] - n, nodes[:, width:]):
            raise ValueError("Expected ordered extruded hex/wedge elements")
        face = nodes[:, width:]
        edges.append(np.stack((face, np.roll(face, 1, axis=1)), axis=-1).reshape(-1, 2))
    pairs, count = np.unique(np.sort(np.vstack(edges), axis=1), axis=0, return_counts=True)
    boundary = pairs[(count == 1) & mask[pairs].all(axis=1)]
    return order_boundary(boundary, np.flatnonzero(mask), section)


def order_boundary(boundary, surface_nodes, section):
    neighbors = {i: [] for i in surface_nodes}
    for a, b in boundary:
        neighbors[a].append(b)
        neighbors[b].append(a)
    ends = [i for i, adj in neighbors.items() if len(adj) == 1]
    if len(ends) != 2 or any(len(adj) not in (1, 2) for adj in neighbors.values()):
        raise ValueError("Expected one continuous exterior SUR_TIRE meridian")
    path = [min(ends, key=lambda i: section[i, 0])]
    while len(path) < len(neighbors):
        nxt = [i for i in neighbors[path[-1]] if len(path) == 1 or i != path[-2]]
        if len(nxt) != 1:
            raise ValueError("Disconnected SUR_TIRE nodes")
        path.append(nxt[0])
    return np.asarray(path)


def check_profile(profile, half_width):
    y, r = profile.T
    if np.ptp(y) < 0.8 * half_width:
        raise ValueError("Tread spans less than 40% of the section width")
    if r.min() < 0.8 * r.max():
        raise ValueError("Tread extends below 80% of outer radius (sidewall/rim included)")
    if np.any(np.hypot(np.diff(y), np.diff(r)) <= 1e-6):
        raise ValueError("Coincident meridian nodes")


def layer_features(points, angle, density, curve):
    y, r = points.T
    stress, strain = np.asarray(curve).T
    if np.any(np.diff(strain) < 0):
        raise ValueError("Expected increasing rebar strain")
    return (np.abs(y).min(), np.abs(y).max(), r.max(), angle, density,
            np.interp(0.005, strain, stress))


def _layers(grid, section, rebar, layer_keys):
    cells = grid.GetCells()
    offsets = vtk_to_numpy(cells.GetOffsetsArray())[:-1]
    ids = vtk_to_numpy(cells.GetConnectivityArray())
    first = (ids[offsets] < len(section)) & (vtk_to_numpy(grid.GetCellTypes()) == 9)
    rows = np.zeros((len(layer_keys), 6))
    for i, key in enumerate(layer_keys):
        if key is None:  # Absent reinforcing layer, not a measured zero stiffness.
            continue
        active = vtk_to_numpy(grid.GetCellData().GetArray(key)) > 0
        starts = offsets[first & active]
        nodes = np.unique(ids[starts[:, None] + np.arange(4)] % len(section))
        if not len(nodes):
            raise ValueError(f"No rebar elements in {key}")
        layer = rebar[key]["layers"][0]
        rows[i] = layer_features(section[nodes], layer["angle"], layer["density"],
                                 rebar[key]["constitutive_parameters"])
    return rows


def read_case(folder: Path, *, labels=False, graph=False, contours=False):
    load = json.loads((folder / "3d.json").read_text(encoding="utf-8-sig"))["final_load"]
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8-sig"))
    rim = (folder / "rim.inp").read_text(encoding="utf-8-sig").splitlines()[1].split(",")
    if len(rim) != 3 or rim[0] != "START":
        raise ValueError(f"{folder}: invalid rim profile")
    rebar = meta["rebar"]
    layer_keys = [next((k for k in (f"belt{i}_0", f"belt_{i}") if k in rebar), None)
                  for i in range(5)]
    layer_keys.append("carcass_0" if "carcass_0" in rebar else "carass_0")
    point_names = ["SUR_TIRE", "SUR_INNER", "node_id"]
    if labels:
        point_names.extend(LABELS)
    cell_names = [*meta["material"], *rebar] if graph or contours else [k for k in layer_keys if k]
    grid = _read_grid(folder / VTU, point_names, cell_names)

    def point(name):
        return vtk_to_numpy(grid.GetPointData().GetArray(name))

    xyz = vtk_to_numpy(grid.GetPoints().GetData())
    off_plane = np.flatnonzero(np.abs(xyz[:, 2]) > 1e-6)
    if not len(off_plane) or not off_plane[0] or len(xyz) % off_plane[0]:
        raise ValueError(f"{folder}: expected an initial +X meridian followed by rotated copies")
    n = off_plane[0]
    section = xyz[:n, [1, 0]]
    mask = point("SUR_TIRE").reshape(-1, n) > 0
    if not np.all(mask == mask[0]):
        raise ValueError(f"{folder}: inconsistent surface across sectors")
    path = _tread_path(grid, mask[0], section)
    profile = section[path]
    check_profile(profile, np.abs(section[:, 0]).max())
    index = path[:, None] + n * np.arange(len(mask))
    x, y, z = np.moveaxis(xyz[index], -1, 0)
    angle = np.arctan2(-z[0], -x[0])
    order = np.argsort(angle)
    angle = angle[order]
    index = index[:, order]
    if (not np.allclose(y, profile[:, 0, None], atol=1e-5, rtol=0)
            or not np.allclose(x[:, order], -profile[:, 1, None] * np.cos(angle), atol=1e-5, rtol=0)
            or not np.allclose(z[:, order], -profile[:, 1, None] * np.sin(angle), atol=1e-5, rtol=0)
            or np.any(np.diff(angle) < 1e-6)):
        raise ValueError(f"{folder}: inconsistent revolution geometry")
    material = meta["material"]
    material_keys = ("tread", "undertread", "sidewall" if "sidewall" in material else "side",
                     "carcass" if "carcass" in material else "carass")
    rubber = [0.0 if k == "undertread" and k not in material
              else sum(material[k]["constitutive_parameters"][:2]) for k in material_keys]
    result = dict(
        profile=profile, angle=angle, node=point("node_id")[index],
        pressure=np.array(load["pressure_bar"] / 10.0),
        force=np.array(load["vertical_load_kg"] * 9.81),
        rim=np.asarray(rim[1:], dtype=float), half_width=np.abs(section[:, 0]).max(),
        rubber=np.array(rubber), layers=_layers(grid, section, rebar, layer_keys),
        inner=section[point("SUR_INNER")[:n] > 0],
    )
    if graph or contours:
        from .section import section_graph, vtu_blocks
        blocks = vtu_blocks(grid, section, meta)
    if graph:
        result.update(section_graph(section, path, blocks))
        result["graph_rubber"] = np.array([
            v if key in material and material[key]["constitutive_type"] == "HYPERELASTIC" else 0.0
            for key, v in zip(material_keys, rubber)
        ])
    if labels:
        result["truth"] = np.stack([point(k)[index] for k in LABELS], axis=-1).astype("f4")
        if not np.any(result["truth"][..., 0] >= CLIP):
            raise ValueError(f"{folder}: no tread contact")
    if result["pressure"] <= 0 or result["force"] <= 0 or not len(result["inner"]):
        raise ValueError(f"{folder}: invalid load or inner surface")
    if len(np.unique(result["node"])) != index.size:
        raise ValueError(f"{folder}: non-unique tread node IDs")
    for key, values in result.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{folder}: non-finite {key}")
    if contours:
        from .remesh import outlines
        inside = np.flatnonzero(point("SUR_INNER")[:n] > 0)
        result["geometry"] = outlines(section, path, inside, blocks, result)
    return result


def _cache(args):
    folder, output, skip_invalid, graph = args
    try:
        data = read_case(folder, labels=True, graph=graph)
    except ValueError as exc:
        if skip_invalid:
            return folder.name, "excluded", str(exc)
        raise ValueError(f"{folder}: {exc}") from exc
    del data["node"]
    np.savez(output / f"{folder.name}.npz", **data)
    return folder.name, "ok", ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--graph", action="store_true", help="Include the full 62-channel section graph")
    parser.add_argument("--skip-invalid", action="store_true", help="Log excluded training jobs")
    args = parser.parse_args()
    jobs = sorted(args.root.glob("job-*"), key=lambda p: int(p.name[4:]))
    if not jobs:
        parser.error(f"No job directories under {args.root}")
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool, (args.output / "manifest.csv").open(
            "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["job", "status", "reason"])
        tasks = ((d, args.output, args.skip_invalid, args.graph) for d in jobs)
        for i, row in enumerate(pool.map(_cache, tasks), 1):
            writer.writerow(row)
            if row[1] != "ok":
                print(*row, file=sys.stderr)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} in {time.perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    main()
