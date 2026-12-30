"""Reader for the supplied expanded, sector-numbered Abaqus tire deck (not arbitrary INP)."""

from io import StringIO
from pathlib import Path
import re

import numpy as np

from .mesh import check_profile, layer_features, order_boundary


def _blocks(path):
    text = re.sub(r"(?m)^\*\*.*$", "", path.read_text(encoding="utf-8-sig"))
    for block in re.split(r"(?m)^\*", text)[1:]:
        header, _, body = block.partition("\n")
        keyword, *options = [s.strip() for s in header.lower().split(",")]
        attributes = dict(o.split("=", 1) for o in options if "=" in o)
        yield keyword, attributes, body.strip()


def _table(body, dtype=float):
    return np.loadtxt(StringIO(body), dtype=dtype, delimiter=",", ndmin=2)


def _sectors(body):
    nodes = _table(body)
    nonzero = np.flatnonzero(abs(nodes[:, 1]) > 1e-6)
    if nodes.shape[1] != 4 or not len(nonzero) or not nonzero[0]:
        raise ValueError("Expected a revolved INP mesh starting on the +Z meridian")
    n = nonzero[0]
    sectors = nodes.reshape(-1, n, 4)
    stride = int(sectors[1, 0, 0] - sectors[0, 0, 0])
    ids = np.arange(1, n + 1) + np.arange(len(sectors))[:, None] * stride
    if stride < n or not np.array_equal(sectors[..., 0], ids):
        raise ValueError("Expected consecutive node IDs with uniform sector offsets")
    section = sectors[0, :, 2:]
    theta = np.arctan2(sectors[:, 0, 1], -sectors[:, 0, 3])
    theta = (theta + np.pi) % (2 * np.pi) - np.pi
    order = np.argsort(theta)
    if (not np.allclose(sectors[..., 2], section[:, 0], atol=1e-5, rtol=0)
            or not np.allclose(sectors[..., 1], np.sin(theta[:, None]) * section[:, 1],
                               atol=1e-5, rtol=0)
            or not np.allclose(sectors[..., 3], -np.cos(theta[:, None]) * section[:, 1],
                               atol=1e-5, rtol=0)
            or np.any(np.diff(theta[order]) < 1e-6)):
        raise ValueError("INP coordinates are not rotated copies of the initial section")
    return section, ids[order].T, theta[order], stride


def _edges(faces, elements, stride, sectors):
    # For extruded C3D6H/C3D8H the lateral faces S3, S4, ... follow the base edges.
    first = [(eid, face) for eid, face in faces if eid < stride]
    if len(first) * sectors != len(faces) or any((eid % stride, face) not in faces
                                                  for eid, face in faces):
        raise ValueError("INP surface labels differ across sectors")
    edges = []
    for eid, face in first:
        nodes = elements[eid]
        if not 3 <= face <= len(nodes) + 2:
            raise ValueError(f"Unexpected face S{face} on element {eid}")
        edges.append((nodes[face - 3], nodes[(face - 2) % len(nodes)]))
    return np.array(edges)


def read_deck(path: Path, *, graph=False, contours=False):
    section = rim = pressure = force = None
    elements, surfaces, cords, assignments = {}, {}, {}, {}
    compounds, curves, rebar = {}, {}, {}
    blocks, laws = [], {}
    for keyword, options, body in _blocks(path):
        name = options.get("name")
        if keyword == "include":
            raise ValueError("Expand INP includes before inference")
        if keyword == "node" and "nset" not in options:
            if section is not None:
                raise ValueError("Expected a single expanded tire node block")
            section, ids, angles, stride = _sectors(body)
        elif keyword == "element":
            if section is None:
                raise ValueError("Missing expanded tire nodes before elements")
            kind = options["type"]
            table = _table(body, np.int64)
            base = table[table[:, 0] < stride]
            if kind == "sfm3d4":
                cords[options["elset"]] = base[:, 1:3] - 1
            elif kind in ("c3d8h", "c3d6h"):
                width = 4 if kind == "c3d8h" else 3
                nodes = base[:, 1:1 + width]
                if not np.array_equal(nodes + stride, base[:, 1 + width:]):
                    raise ValueError("Unexpected INP solid extrusion order")
                elements.update(zip(base[:, 0], nodes - 1))
                if graph or contours:
                    blocks.append((options["elset"], nodes - 1))
            else:
                raise ValueError(f"Unsupported INP element {kind}")
        elif keyword == "surface" and name in ("sur_tire", "sur_inner"):
            faces = _table(re.sub(r",\s*[sS]", ",", body), np.int64)
            surfaces[name] = set(map(tuple, faces))
        elif keyword == "surface" and name == "sur_riml":
            start, radius, half = body.splitlines()[0].split(",")
            if start.strip().lower() != "start":
                raise ValueError("Expected START on left rim")
            rim = np.array([float(radius), float(half)])
        elif keyword == "material":
            material = name
        elif keyword == "hyperelastic" and options.get("n") == "1":
            parameters = _table(body)[0]
            compounds[material] = parameters[:2].sum()
            laws[material] = ("HYPERELASTIC", parameters)
        elif (graph or contours) and keyword == "elastic":
            laws[material] = ("ELASTIC", _table(body)[0])
        elif keyword == "solid section":
            assignments[options["elset"]] = options["material"]
        elif keyword == "uniaxial test data":
            curves[material] = _table(body)
        elif keyword == "surface section":
            current_layer = options["elset"]
        elif keyword == "rebar layer":
            _, area, spacing, offset, cord, angle = [v.strip() for v in body.lower().split(",")]
            if float(area) != 1 or float(offset) != 0:
                raise ValueError("Only unit-area rebar with zero offset is supported")
            rebar[current_layer] = (float(angle), float(spacing), curves[cord])
        elif keyword in ("dsload", "cload"):
            for line in body.lower().splitlines():
                target, component, value = [s.strip() for s in line.split(",")]
                if (keyword, target, component) == ("dsload", "sur_inner", "p"):
                    pressure = float(value)
                elif (keyword, target, component) == ("cload", "road", "3"):
                    force = float(value)
    if section is None or rim is None or not pressure or not force or min(pressure, force) <= 0:
        raise ValueError("Expected tire nodes, SUR_RIML, SUR_INNER pressure and ROAD load")
    tire, inner = surfaces["sur_tire"], surfaces["sur_inner"]
    boundary = _edges(tire - inner, elements, stride, len(angles))
    path = order_boundary(boundary, np.unique(boundary), section)
    inside = np.unique(_edges(inner, elements, stride, len(angles)))
    half_width = np.max(abs(section[:, 0]))
    check_profile(section[path], half_width)
    layers = np.zeros((6, 6))
    for i, key in enumerate([f"belt{j}_0" for j in range(5)] + ["carcass_0"]):
        if key in cords:
            layers[i] = layer_features(section[np.unique(cords[key])], *rebar[key])
        elif key in rebar or key in ("carcass_0", "belt1_0", "belt2_0"):
            raise ValueError(f"Missing cord elements: {key}")
    rubber = [compounds[assignments[k]] for k in ("tread", "undertread", "sidewall", "carcass")]
    data = dict(profile=section[path], node=ids[path], angle=angles, pressure=np.array(pressure),
                force=np.array(force), rim=rim, half_width=half_width, layers=layers,
                rubber=np.array(rubber), inner=section[inside])
    if graph or contours:
        parts = [(k, nodes, *laws[assignments[k]], None) for k, nodes in blocks]
        for key, edges in cords.items():
            angle, spacing, curve = rebar[key]
            parts.append((key, edges, "RAWDATA", curve, (angle, spacing, 0.0)))
    if graph:
        from .section import section_graph
        data.update(section_graph(section, path, parts), graph_rubber=np.array(rubber))
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("Non-finite INP parameters")
    if contours:
        from .remesh import outlines
        data["geometry"] = outlines(section, path, inside, parts, data)
    return data, len(tire & inner)
