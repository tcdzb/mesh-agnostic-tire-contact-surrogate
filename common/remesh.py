"""MRSM (internal v8) geometry contract, conforming component remesh and ordered surface transfer."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time

import gmsh
from matplotlib.path import Path as Polygon
import numpy as np
from scipy.spatial import cKDTree
import shapely as sh

from .mesh import CLIP, check_profile, layer_features, read_case
from .section import material_name, section_graph


SCHEMA = "tire-section-1"
SURFACE_MM = 1.2
BULK_MM = 3.5
CHORD_MM = .08
CORNER_DEG = 25.
MAX_GROWTH = 2.1
MAX_CV = .30
TRAIN_DEGREES = np.r_[np.arange(-180, -40, 5), np.arange(-40, 41), np.arange(45, 180, 5)]


def _area(p):
    q = np.roll(p, -1, axis=-2)
    return .5 * np.sum(p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0], axis=-1)


def _traces(edges, points):
    outgoing = defaultdict(list)
    incoming = defaultdict(int)
    for i, j in edges:
        outgoing[i].append(j)
        incoming[j] += 1
    starts = sorted(outgoing, key=lambda k: (incoming[k] >= len(outgoing[k]), *points[k]))
    traces = []
    for start in starts:
        while outgoing[start]:
            chain = [start]
            while outgoing[chain[-1]]:
                j = outgoing[chain[-1]].pop()
                chain.append(j)
                if j == start:
                    break
            traces.append(np.asarray(chain))
    return traces


def _coverage(parts):
    # Some exports contain duplicate faces, collapsed seams or sub-millimetre overlaps.
    # Accept only a common precision at which no part is lost or overlaps another.
    area = sh.area(parts)
    if area.min() <= 0:
        raise ValueError("Empty material region")
    if sh.coverage_is_valid(parts) and sh.minimum_clearance(parts).min() > 5e-5:
        return sh.orient_polygons(parts), 0., 0.
    overlap = max(0., float(area.sum() - sh.union_all(parts).area))
    if overlap > 1.:
        raise ValueError(f"Ambiguous component overlap: {overlap:.6g} mm²")
    for tolerance in (.0001, .001, .002, .005, .01, .015, .02, .025, .03, .04):
        surfaces = sh.set_precision(parts, tolerance)
        if not sh.coverage_is_valid(surfaces):
            # Node both sides of T-junctions. Only for tiny overlaps, give the
            # smaller component priority so a thin reinforcing strip is not lost.
            network = sh.union_all(sh.boundary(surfaces), grid_size=tolerance)
            patches = sh.get_parts(sh.polygonize(sh.get_parts(network)))
            covered = sh.contains(surfaces[:, None], sh.point_on_surface(patches))
            owner = np.where(covered, area[:, None], np.inf).argmin(axis=0)
            surfaces = np.array([sh.union_all(patches[(owner == i) & covered[i]], grid_size=tolerance)
                                 for i in range(len(parts))])
        if (sh.is_valid(surfaces).all() and sh.coverage_is_valid(surfaces)
                and sh.minimum_clearance(surfaces).min() > 5e-5
                and np.max(abs(sh.area(surfaces) / area - 1)) <= .005):
            return sh.orient_polygons(surfaces), tolerance, overlap
    raise ValueError("Cannot resolve component interfaces within the area tolerance")


def outlines(section, path, inside, blocks, data):
    """Discard solid element connectivity and all interior nodes after tracing the CAD-like contours."""
    materials, plies = {}, {}
    solids = defaultdict(list)
    for name, nodes, law, pars, layer in blocks:
        item = dict(law=law, parameters=np.asarray(pars).tolist())
        if layer is not None:
            chains = [section[chain].tolist() for chain in _traces(nodes, section)]
            plies[name] = dict(**item, layer=list(layer), paths=chains)
            continue
        if name in materials and materials[name] != item:
            raise ValueError(f"{name}: inconsistent material definition")
        materials[name] = item
        cells = sh.polygons(section[nodes])
        if not sh.is_valid(cells).all() or np.any(sh.area(cells) < 1e-10):
            raise ValueError(f"{name}: degenerate source face")
        solids[name].extend(cells)
    regions = np.array([sh.union_all(cells) for cells in solids.values()])
    cleaned, tolerance, overlap = _coverage(regions)
    points = np.unique(sh.get_coordinates(cleaned), axis=0)
    lookup = cKDTree(points)
    for key, region in zip(materials, cleaned):
        rings = sh.get_rings(sh.get_parts(region))
        materials[key]["loops"] = [lookup.query(sh.get_coordinates(ring)[:-1])[1].tolist() for ring in rings]
    distance, surface = lookup.query(section[path])
    delta, inner = lookup.query(section[inside])
    if (distance.max() > tolerance + 1e-6 or delta.max() > .04
            or len(np.unique(surface)) != len(path)):
        raise ValueError("Tire or liner landmarks not found in component outlines")
    points[surface] = section[path]
    return dict(schema=SCHEMA, points=points.tolist(), tread=surface.tolist(),
                inner=np.unique(inner).tolist(), materials=materials, plies=plies,
                repair_mm=tolerance, overlap_mm2=overlap, liner_snap_mm=float(delta.max()),
                union_areas=dict(zip(materials, sh.area(regions).tolist())),
                rim=data["rim"].tolist(), pressure_bar=float(data["pressure"] * 10),
                load_n=float(data["force"]))


def arc(points):
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if not np.isfinite(lengths).all() or not len(lengths) or np.any(lengths <= 1e-7):
        raise ValueError("Expected finite distinct polyline vertices")
    return np.r_[0., np.cumsum(lengths)]


def transfer(knots, values, query):
    """Interpolate on an ordered curve, never across a groove via Euclidean distance."""
    if (len(knots) != len(values) or len(knots) < 2 or np.any(np.diff(knots) <= 0)
            or np.min(query) < knots[0] - 1e-7 or np.max(query) > knots[-1] + 1e-7):
        raise ValueError("Invalid curve or query outside its support")
    right = np.searchsorted(knots, query).clip(1, len(knots) - 1)
    w = ((query - knots[right-1]) / (knots[right] - knots[right-1])).clip(0, 1)
    w = w.reshape((-1,) + (1,) * (values.ndim - 1))
    return values[right-1] * (1 - w) + values[right] * w


def angular_transfer(source, values, target):
    if len(source) != values.shape[1] or np.any(np.diff(source) <= 0):
        raise ValueError("Invalid angular stations")
    extended = np.r_[source[-1] - 2*np.pi, source, source[0] + 2*np.pi]
    field = np.concatenate((values[:, -1:], values, values[:, :1]), axis=1)
    return transfer(extended, field.swapaxes(0, 1), target).swapaxes(0, 1)


def resample(points, spacing, fixed=()):
    s = arc(points)
    direction = np.diff(points, axis=0)
    turns = abs(np.diff(np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))))
    anchors = np.unique(np.r_[0, np.flatnonzero(turns >= np.deg2rad(CORNER_DEG)) + 1,
                            np.asarray(fixed, dtype=int), len(points)-1])
    for _ in range(16):
        steps = np.maximum(1, np.ceil(np.diff(s[anchors]) / spacing - 1e-9).astype(int))
        positions = np.r_[np.concatenate([np.linspace(a, b, k, endpoint=False)
                                          for a, b, k in zip(s[anchors[:-1]], s[anchors[1:]], steps)]), s[-1]]
        # Grade the transition away from short, geometrically mandatory edges.
        for _ in range(20):
            samples = transfer(s, points, positions)
            length = np.diff(arc(samples))
            split = length > MAX_GROWTH * np.minimum(np.r_[length[0], length[:-1]],
                                                     np.r_[length[1:], length[-1]])
            if not split.any():
                break
            mid = ((positions[1:] + positions[:-1]) / 2)[split]
            positions = np.sort(np.r_[positions, mid])
        else:
            raise ValueError("Edge grading did not converge")
        error = np.linalg.norm(transfer(positions, samples, s) - points, axis=1)
        if error.max() <= CHORD_MM:
            return samples, positions, float(error.max())
        anchors = np.union1d(anchors, np.flatnonzero(error > CHORD_MM))
    raise ValueError("Cannot meet the chord tolerance")


def _regular_boundary(geometry):
    points = np.asarray(geometry["points"], dtype=float)
    path = np.asarray(geometry["tread"], dtype=int)
    inside = np.asarray(geometry["inner"], dtype=int)
    loops = {name: [np.asarray(a, dtype=int) for a in spec["loops"]]
             for name, spec in geometry["materials"].items()}
    rings = [a for group in loops.values() for a in group]
    if not rings or any(len(a) < 3 or len(np.unique(a)) != len(a) for a in rings):
        raise ValueError("Each loop needs three or more distinct vertices without a repeated end")
    all_ids = np.concatenate(rings)
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
            or points[:, 1].min() <= 0 or min(all_ids) < 0 or max(all_ids) >= len(points)
            or len(np.unique(points, axis=0)) != len(points)
            or len(path) < 3 or len(np.unique(path)) != len(path) or not len(inside)
            or not np.isin(np.r_[path, inside], all_ids).all()):
        raise ValueError("Invalid contour coordinates, loops, tread or inner boundary")
    sides = np.vstack([np.column_stack((a, np.roll(a, 1))) for a in rings])
    keys, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    outside = set(map(tuple, keys[counts == 1]))
    if any(tuple(sorted(e)) not in outside for e in zip(path[:-1], path[1:])):
        raise ValueError("Tread must follow the exterior in order")
    profile = points[path]
    if profile[0, 0] >= profile[-1, 0]:
        raise ValueError("Tread must run from negative to positive Y")
    check_profile(profile, np.max(abs(points[:, 0])))
    # Material junctions and corners must survive even when closer than the target pitch.
    junctions = np.bincount(all_ids, minlength=len(points))[path] > 1
    for step in (SURFACE_MM, 1., .8, .6):
        tread, positions, error = resample(profile, step, np.flatnonzero(junctions))
        pitch = np.diff(arc(tread))
        quality = surface_quality(tread)
        if (pitch.std() / pitch.mean() <= MAX_CV and quality["surface_p05"] >= .60
                and quality["surface_min"] >= .20):
            break
    else:
        raise ValueError("Cannot regularize tread without losing corners")
    boundary = points.tolist()
    new_path = np.empty(len(tread), dtype=int)
    s = arc(profile)
    keep = set()
    insertions = defaultdict(list)
    for j, at in enumerate(positions):
        k = int(np.searchsorted(s, at, side="right")) - 1
        if abs(s[k] - at) <= 1e-8:
            new_path[j] = path[k]
            keep.add(path[k])
        else:
            new_path[j] = len(boundary)
            boundary.append(tread[j].tolist())
            insertions[path[k], path[k+1]].append(new_path[j])
    removed = set(path) - keep
    for group in loops.values():
        for j, loop in enumerate(group):
            result = []
            for i, k in zip(loop, np.roll(loop, -1)):
                if i not in removed:
                    result.append(i)
                result.extend(insertions.get((i, k), ()))
                result.extend(reversed(insertions.get((k, i), ())))
            group[j] = np.asarray(result, dtype=int)
    return np.asarray(boundary), loops, new_path, inside, positions, error


def _number_by_coordinates(geometry):
    """Keep the mesher's point insertion order independent of JSON vertex IDs."""
    points = np.asarray(geometry["points"], float)
    precision = float(geometry.get("point_grid_mm", 0.))
    if not 0 <= precision <= .04 or points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Invalid contour coordinate array or point grid")
    keys = np.floor(points / precision + .5) if precision else points
    order = np.lexsort((points[:, 1], points[:, 0], keys[:, 1], keys[:, 0]))
    inverse = np.argsort(order)

    def renumber(indices):
        ids = np.asarray(indices)
        if ids.dtype.kind not in "iu" or ids.ndim != 1 or np.any((ids < 0) | (ids >= len(points))):
            raise ValueError("Expected zero-based point indices")
        return inverse[ids].tolist()

    geometry["points"] = points[order].tolist()
    for name in ("tread", "inner"):
        geometry[name] = renumber(geometry[name])
    for part in geometry["materials"].values():
        part["loops"] = [renumber(loop) for loop in part["loops"]]


def _polygons(points, loops):
    signed = [_area(points[loop]) for loop in loops]
    outer = {i: [] for i, area in enumerate(signed) if area > 0}
    for i, area in enumerate(signed):
        if area > 0:
            continue
        containers = [k for k in outer if Polygon(points[loops[k]]).contains_point(points[loops[i][0]])]
        if not containers or area == 0:
            raise ValueError("Expected counterclockwise exterior and clockwise holes")
        outer[min(containers, key=signed.__getitem__)].append(loops[i])
    return [[loops[i], *holes] for i, holes in outer.items()]


def _triangulate(points, loops, tread, inside):
    components = {key: _polygons(points, group) for key, group in loops.items()}
    polygons = [sh.Polygon(points[outer], [points[h] for h in holes])
                for group in components.values() for outer, *holes in group]
    if not sh.is_valid(polygons).all() or not sh.coverage_is_valid(polygons):
        raise ValueError("Invalid or overlapping components after boundary sampling")
    if gmsh.isInitialized():
        raise RuntimeError("Remeshing requires an isolated Gmsh session")
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.Algorithm", 6)
        gmsh.option.setNumber("Mesh.MeshSizeMax", BULK_MM)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.model.add("section")
        geo, mesh = gmsh.model.geo, gmsh.model.mesh
        used = np.unique(np.concatenate([a for group in loops.values() for a in group]))
        surface = set(tread)
        vertices = {i: geo.addPoint(*points[i], 0, SURFACE_MM if i in surface else BULK_MM) for i in used}
        curves = {}
        tread_edges = {tuple(sorted(pair)) for pair in zip(tread[:-1], tread[1:])}
        regions = defaultdict(list)
        for name in sorted(loops):
            for polygon in components[name]:
                rings = []
                for loop in polygon:
                    lines = []
                    for i, j in zip(loop, np.roll(loop, -1)):
                        key = min(i, j), max(i, j)
                        if key not in curves:
                            line = geo.addLine(vertices[key[0]], vertices[key[1]])
                            curves[key] = line
                            if key in tread_edges:
                                geo.mesh.setTransfiniteCurve(line, 2)
                        lines.append(curves[key] if i < j else -curves[key])
                    rings.append(geo.addCurveLoop(lines))
                regions[name].append(geo.addPlaneSurface(rings))
        if not tread_edges.issubset(curves):
            raise ValueError("Tread skips a contour edge")
        geo.synchronize()
        mesh.generate(2)
        ids, xyz, _ = mesh.getNodes()
        nodes = xyz.reshape(-1, 3)[:, :2].copy()
        index = np.full(int(ids.max()) + 1, -1)
        index[ids] = np.arange(len(ids))
        distance, idx = cKDTree(nodes).query(points[np.r_[tread, inside]])
        if distance.max() > 1e-6 or len(np.unique(idx[:len(tread)])) != len(tread):
            raise ValueError("Lost boundary landmarks in triangulation")
        faces = {}
        for key, tags in regions.items():
            chunks = []
            for tag in tags:
                types, _, connectivity = mesh.getElements(2, tag)
                if list(types) != [2]:
                    raise ValueError(f"{key}: expected linear triangles, got {types}")
                chunks.append(index[connectivity[0].reshape(-1, 3)])
            faces[key] = np.vstack(chunks)
        return nodes, faces, idx[:len(tread)], idx[len(tread):]
    finally:
        gmsh.finalize()


@dataclass
class TriMesh:
    section: np.ndarray
    path: np.ndarray
    parts: list
    positions: np.ndarray
    quality: dict

    def arrays(self):
        result = {"section_y_r": self.section, "tread_index": self.path,
                  "part_names": np.array([item[0] for item in self.parts])}
        for label, width in [("triangles", 3), ("cords", 2)]:
            parts = [(i, item[1]) for i, item in enumerate(self.parts) if item[1].shape[1] == width]
            result[label] = np.vstack([cells for _, cells in parts]).astype(np.int32)
            result[label + "_part"] = np.repeat([i for i, _ in parts],
                                                [len(cells) for _, cells in parts]).astype(np.int32)
        return result


def _checks(nodes, path, faces, points, loops, original, chord):
    cells = np.vstack(list(faces.values()))
    tri = nodes[cells]
    twice = 2 * _area(tri)
    if not np.isfinite(twice).all() or twice.min() <= 1e-9:
        raise ValueError("Inverted or degenerate triangle")
    lengths = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2)
    shape = 2 * np.sqrt(3) * twice / np.sum(lengths**2, axis=1)
    errors = []
    for key, group in loops.items():
        target_area = sum(_area(points[ring]) for ring in group)
        errors.append(abs(_area(nodes[faces[key]]).sum() - target_area) / target_area)
    if max(errors) > 1e-6:
        raise ValueError("Material area changed during meshing")
    edges = np.sort(np.stack((cells, np.roll(cells, 1, axis=1)), axis=2).reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    exterior = set(map(tuple, unique[counts == 1]))
    if counts.max() > 2 or any(tuple(sorted(e)) not in exterior for e in zip(path[:-1], path[1:])):
        raise ValueError("Nonconforming triangles or missing tread edge")
    pitch = np.diff(arc(nodes[path]))
    old = np.diff(arc(original))
    growth = np.max(np.maximum(pitch[:-1] / pitch[1:], pitch[1:] / pitch[:-1]))
    if (pitch.max() > SURFACE_MM + 1e-6 or chord > CHORD_MM or
            growth > MAX_GROWTH + 1e-6 or pitch.std() / pitch.mean() > MAX_CV + 1e-6):
        raise ValueError("Tread pitch or geometry tolerance exceeded")
    return dict(parts=len(faces), triangles=len(tri), old_rows=len(original), rows=len(path),
                growth=float(growth), mean_mm=float(pitch.mean()),
                old_cv=float(old.std()/old.mean()), cv=float(pitch.std()/pitch.mean()),
                min_mm=float(pitch.min()), max_mm=float(pitch.max()), chord_mm=chord,
                worst_part_area_error=float(max(errors)), triangle_min=float(shape.min()),
                triangle_p05=float(np.percentile(shape, 5)))


def build(geometry):
    if geometry["schema"] != SCHEMA:
        raise ValueError("Unsupported cross-section geometry schema")
    if np.shape(geometry["rim"]) != (2,) or np.min(geometry["rim"]) <= 0:
        raise ValueError("Expected positive [rim_radius, rim_half_width] in mm")
    boundary, loops, tread, inside, at, error = _regular_boundary(geometry)
    original = boundary[geometry["tread"]]
    nodes, faces, path, inner = _triangulate(boundary, loops, tread, inside)
    quality = _checks(nodes, path, faces, boundary, loops, original, error)
    source_points = np.asarray(geometry["points"])
    drift = []
    for key, spec in geometry["materials"].items():
        source_area = geometry["union_areas"][key] if "union_areas" in geometry else sum(
            _area(source_points[ring]) for ring in spec["loops"])
        if source_area <= 0:
            raise ValueError(f"{key}: invalid signed region area")
        drift.append(abs(_area(nodes[faces[key]]).sum() / source_area - 1))
    if max(drift) > .01:
        raise ValueError("Component area drift exceeds 1%")
    quality["max_area_drift_pct"] = 100 * float(max(drift))
    quality["interface_snap_mm"] = geometry.get("repair_mm", 0.)
    quality["overlap_mm2"] = geometry.get("overlap_mm2", 0.)
    quality["liner_snap_mm"] = geometry.get("liner_snap_mm", 0.)
    quality.update(surface_quality(nodes[path]))
    if quality["surface_p05"] < .60 or quality["surface_min"] < .20:
        raise ValueError("Generated tread triangles fail the minimum quality thresholds")
    parts = []
    rubber = {}
    for key, triangles in faces.items():
        m = geometry["materials"][key]
        parts.append((key, triangles, m["law"], m["parameters"], None))
        rubber[material_name(key)] = sum(m["parameters"][:2]) if m["law"] == "HYPERELASTIC" else 0.
    chunks = [nodes]
    layers = np.zeros((6, 6))
    layer_ids = {**{f"belt{i}": i for i in range(5)}, "carcass": 5}
    count = len(nodes)
    for key, ply in sorted(geometry["plies"].items()):
        lines = []
        for polyline in ply["paths"]:
            pts = np.asarray(polyline, float)
            fixed = np.unique([np.argmin(abs(pts[:, 0])), np.argmax(abs(pts[:, 0])), np.argmax(pts[:, 1])])
            curve = resample(pts, BULK_MM, fixed)[0]
            ids = np.arange(len(curve)) + count
            lines.append(np.column_stack((ids[:-1], ids[1:])))
            chunks.append(curve)
            count += len(curve)
        segments = np.vstack(lines)
        angle, spacing, offset = ply["layer"]
        parts.append((key, segments, ply["law"], ply["parameters"], (angle, spacing, offset)))
        name = material_name(key, True)
        if name in layer_ids:
            layers[layer_ids[name]] = layer_features(np.vstack(chunks[-len(lines):]), angle, spacing, ply["parameters"])
    section = np.vstack(chunks)
    if not (layers[[1, 2, 5], 1] > 0).all():
        raise ValueError("Missing primary belt or carcass")
    controls = np.array([rubber["tread"], rubber.get("undertread", 0.), rubber["sidewall"], rubber["carcass"]])
    data = dict(profile=section[path], angle=np.deg2rad(TRAIN_DEGREES),
                pressure=np.array(geometry["pressure_bar"] / 10.), force=np.array(geometry["load_n"]),
                rim=np.asarray(geometry["rim"], float), half_width=np.max(abs(nodes[:, 0])),
                rubber=controls, graph_rubber=controls, layers=layers, inner=nodes[inner],
                source_s=arc(original), mesh_s=at, **section_graph(section, path, parts))
    if data["pressure"] <= 0 or data["force"] <= 0 or not all(np.isfinite(v).all() for v in data.values()):
        raise ValueError("Invalid load or non-finite remesh data")
    return data, TriMesh(section, path, parts, at, quality)


def prediction_input(source):
    from .deck import read_deck
    overlap = 0
    if source.suffix.lower() == ".json":
        geometry = json.loads(source.read_text(encoding="utf-8-sig"))
        if geometry.get("schema") != SCHEMA:
            raise ValueError(f"Expected {SCHEMA} geometry JSON")
        _number_by_coordinates(geometry)
        data, mesh = build(geometry)
        return data, mesh, geometry, None, overlap
    if source.suffix.lower() == ".inp":
        raw, overlap = read_deck(source, contours=True)
    else:
        raw = read_case(source, contours=True)
    data, mesh = from_source(raw)
    geometry = raw.pop("geometry")
    geometry["point_grid_mm"] = geometry["repair_mm"]
    # Reference areas describe this import, not a new design edited from the exported outline.
    for key in ("union_areas", "repair_mm", "overlap_mm2", "liner_snap_mm"):
        del geometry[key]
    return data, mesh, geometry, raw, overlap


def subdivisions(profile):
    target = min(SURFACE_MM, np.median(np.diff(arc(profile))) * 1.05)
    return max(1, int(np.ceil(np.deg2rad(1.) * profile[:, 1].max() / target)))


def surface_quality(profile):
    """Measure one sector: all other initial tread triangles are rigid rotations."""
    n = subdivisions(profile)
    angle = np.deg2rad(1. / n)
    y, r = profile.T
    a = np.column_stack((y, r, np.zeros(len(r))))
    b = np.column_stack((y, r * np.cos(angle), r * np.sin(angle)))
    faces = np.vstack((np.stack((a[:-1], b[:-1], b[1:]), axis=1),
                       np.stack((a[:-1], b[1:], a[1:]), axis=1)))
    edges = np.roll(faces, -1, axis=1) - faces
    area2 = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    q = 2 * np.sqrt(3) * area2 / np.sum(edges**2, axis=(1, 2))
    if q.min() <= 0:
        raise ValueError("Degenerate tread triangulation")
    return dict(sectors=360 * n, circumferential_mm=float(r.max() * angle),
                surface_min=float(q.min()), surface_p05=float(np.percentile(q, 5)))


def from_source(source):
    data, mesh = build(source["geometry"])
    if "truth" in source:
        values = transfer(data["source_s"], source["truth"], data["mesh_s"])
        data["truth"] = angular_transfer(source["angle"], values, data["angle"]).astype("f4")
        if not np.isfinite(data["truth"]).all() or data["truth"][..., 0].max() < CLIP:
            raise ValueError("Missing or non-finite interpolated labels")
    return data, mesh


def on_source(data, field, angles):
    values = transfer(data["mesh_s"], field, data["source_s"])
    return angular_transfer(data["angle"], values, angles)


def _cache_case(task):
    folder, output = task
    source = read_case(folder, labels=True, contours=True)
    data, mesh = from_source(source)
    restored = on_source(data, data["truth"], source["angle"])
    error = abs(restored - source["truth"])
    true = source["truth"][..., 0]
    mae = error[true >= CLIP].mean(axis=0)
    row = dict(job=folder.name, **mesh.quality,
               roundtrip_mae_mpa=mae[0], roundtrip_dx_mm=mae[1],
               roundtrip_dy_mm=mae[2], roundtrip_dz_mm=mae[3],
               roundtrip_peak_abs_mpa=abs(restored[..., 0].max() - true.max()))
    np.savez_compressed(output / f"{folder.name}.npz", **data, **mesh.arrays())
    return row


def cache_cases(root, output, workers=4):
    entries = [d.name for d in sorted(root.glob("job-*"))]
    if not entries or len(set(entries)) != len(entries):
        raise ValueError("Expected unique, nonempty input cases")
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool, (output / "quality.csv").open(
            "w", newline="", encoding="utf-8-sig") as file:
        tasks = [(root / k, output) for k in entries]
        futures = [pool.submit(_cache_case, task) for task in tasks]
        failures = []
        writer = None
        for i, future in enumerate(futures):
            if future.exception() is not None:
                failures.append(f"{entries[i]}: {future.exception()}")
                continue
            row = future.result()
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            if (i + 1) % 50 == 0 or i + 1 == len(entries):
                file.flush()
                print(f"{i+1}/{len(entries)} in {time.perf_counter() - start:.1f} s", flush=True)
        if failures:
            raise RuntimeError(f"{len(failures)} remesh failures:\n" + "\n".join(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cache_cases(args.root, args.output, args.workers)
