"""Multi-scale section-graph operators on one complete revolved FE sector."""

import re

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from vtkmodules.util.numpy_support import vtk_to_numpy


MATERIAL_NAMES = (
    "tread", "undertread", "carcass", "sidewall", "bead", "softapex", "hardapex", "ubf",
    "inner", "underinner", "uperinner", "underliner", "under", "abrasion", "strength",
    "strength_left", "strength_right", "belt", "belt0", "belt1", "belt2", "belt3", "belt4",
    "fiber", "fiber1", "fiber2", "beadchafer", "beadedge", "beltedge", "beadstrip",
    "beltstrip", "strip", "strip1", "xingjiao", "xingjiaobelt", "xingjiaobead",
    "xingjiaobead1", "xingjiaobead2",
)
ALIASES = {"carass": "carcass", "side": "sidewall", "unperinner": "uperinner",
           "upinner": "uperinner", "soft": "softapex", "hard": "hardapex",
           "beltxingjiao": "xingjiaobelt", "beadxingjiao": "xingjiaobead"}
STRAINS = (.0005, .002, .005, .01, .02)
N_REGIONS = 64
HOPS = (0, 2, 8, 24)


def material_name(key, cord=False):
    key = key.lower()
    if cord:
        key = key.replace("_", "") if re.fullmatch(r"belt_[0-4]", key) else key.removesuffix("_0")
    return ALIASES.get(key, key)


def cell_alias(name, available, required):
    # "under" is used for the liner in some exports and the undertread in others.
    # Match only an unclaimed, unique partner; never guess between the two.
    candidates = []
    for key in available.keys() - {k.lower() for k in required}:
        if material_name(key) == material_name(name) or {key, name} in ({"under", "underinner"}, {"under", "undertread"}):
            candidates.append(available[key])
    if len(candidates) != 1:
        raise ValueError(f"Cannot resolve cell set {name}: {candidates}")
    return candidates[0]


def material_code(name, law, parameters, layer=None):
    if law == "RAWDATA" and len(parameters) == 1:
        if not name.startswith("fiber") or list(parameters[0]) != [1.1e9, .4]:
            raise ValueError(f"{name}: cannot interpolate a single stress-strain point")
        law, parameters = "ELASTIC", parameters[0]
    part = material_name(name, layer is not None)
    if part not in MATERIAL_NAMES:
        raise ValueError(f"Unknown section region: {name}")
    rubber = np.zeros(3)
    elastic = np.zeros(2)
    stress = np.zeros(len(STRAINS))
    if law == "HYPERELASTIC":
        c10, c01, d1 = parameters
        rubber[:] = (c10, c01, d1 * 500)
    elif law == "ELASTIC":
        modulus, poisson = parameters
        if modulus <= 0:
            raise ValueError(f"{name}: expected positive elastic modulus")
        elastic[:] = (np.log10(1 + modulus) / 6, poisson)
    elif law == "RAWDATA" and layer is not None:
        sigma, strain = np.asarray(parameters).T
        if np.any(np.diff(strain) < 0):
            raise ValueError(f"{name}: unordered stress-strain curve")
        stress[:] = np.interp(STRAINS, strain, sigma) / 1000
    else:
        raise ValueError(f"Unsupported constitutive law {name}: {law}")
    cord = np.zeros(5)
    if layer is not None:
        angle, spacing, offset = layer
        if spacing <= 0:
            raise ValueError(f"{name}: expected positive spacing")
        radians = np.deg2rad(2 * angle)
        cord[:] = (np.sin(radians), np.cos(radians), np.log1p(spacing), 1 / spacing, offset)
    stiff_solid = layer is None and law == "ELASTIC" and material_name(name) != "bead"
    return np.r_[layer is not None, stiff_solid, rubber, elastic, cord, stress].astype("f4")


def vtu_blocks(grid, section, meta):
    cells = grid.GetCells()
    starts = vtk_to_numpy(cells.GetOffsetsArray())[:-1]
    ids = vtk_to_numpy(cells.GetConnectivityArray())
    types = vtk_to_numpy(grid.GetCellTypes())
    n = len(section)
    sector = ids[starts] // n
    selected = np.flatnonzero(((types == 9) & (sector == 0)) |
                              (np.isin(types, (12, 13)) & (sector == 1)))
    covered = np.zeros(len(selected), dtype=int)
    blocks = []
    for category in ("material", "rebar"):
        for key, spec in meta[category].items():
            mask = vtk_to_numpy(grid.GetCellData().GetArray(key))[selected] > 0
            covered += mask
            indices = selected[mask]
            if not len(indices):
                continue
            for kind in np.unique(types[indices]):
                cord = kind == 9
                if cord != (category == "rebar"):
                    raise ValueError(f"{key}: incorrect VTK cell type {kind}")
                offsets = starts[indices[types[indices] == kind]]
                width = {12: 4, 13: 3, 9: 2}[kind]
                nodes = ids[offsets[:, None] + np.arange(width)]
                layer = None
                if cord:
                    opposite = ids[offsets[:, None] + [3, 2]]
                    if not np.array_equal(nodes + n, opposite):
                        raise ValueError(f"{key}: inconsistent reinforcement winding")
                    (ply,) = spec["layers"]
                    layer = (ply["angle"], ply["density"], ply["offset"])
                else:
                    nodes = nodes - n
                part = "underinner" if key == "under" and "undertread" in meta["material"] else key
                blocks.append((part, nodes, spec["constitutive_type"], spec["constitutive_parameters"], layer))
    if np.any(covered != 1):
        raise ValueError(f"Expected exactly one material per cell: {(covered != 1).sum()} violations")
    return blocks


def _normalize(matrix):
    total = np.asarray(matrix.sum(axis=1)).ravel()
    return matrix.multiply((1 / np.maximum(total, 1e-8))[:, None]).tocsr()


def section_graph(section, path, blocks):
    n = len(section)
    solid = np.zeros(n, bool)
    cord = np.zeros(n, bool)
    edges, features, vertices = [], [], []
    tangents = np.zeros((n, 3), dtype="f4")
    for name, nodes, law, parameters, layer in blocks:
        if not len(nodes) or nodes.min() < 0 or nodes.max() >= n:
            raise ValueError(f"{name}: invalid section connectivity")
        code = material_code(name, law, parameters, layer)
        features.append(np.broadcast_to(code, (nodes.size, len(code))))
        vertices.append(nodes.ravel())
        if layer is None:
            solid[nodes] = True
            edges.append(np.column_stack((nodes.ravel(), np.roll(nodes, -1, axis=1).ravel())))
        else:
            cord[nodes] = True
            edges.append(nodes)
            # Keep the directed meridian tangent before symmetrizing the propagation graph.
            delta = section[nodes[:, 1]] - section[nodes[:, 0]]
            length = np.linalg.norm(delta, axis=1)
            if np.any(length <= 1e-8):
                raise ValueError(f"{name}: zero-length cord segment")
            for i in (0, 1):
                np.add.at(tangents[:, :2], nodes[:, i], delta / length[:, None])
                np.add.at(tangents[:, 2], nodes[:, i], 1 - 2 * i)
    idx = np.concatenate(vertices)
    degree = np.bincount(idx, minlength=n)
    if np.any(degree == 0) or not solid[path].all() or not cord.any():
        raise ValueError("Missing solid, surface or reinforcement coverage in the section")
    attrs = np.vstack(features)
    x = np.zeros((n, attrs.shape[1]), dtype="f4")
    np.add.at(x, idx, attrs)
    x /= degree[:, None]
    tangents /= degree[:, None]
    y, r = section.T
    lateral = y / np.max(abs(y))
    depth = (r.max() - r) / np.ptp(r)
    x = np.column_stack((x, tangents, lateral, abs(lateral), depth, np.log1p(degree))).astype("f4")

    # Embedded cords do not share node IDs with the rubber; approximate their host
    # coupling by inverse-distance interpolation, not by joining across the groove.
    pairs = np.vstack(edges)
    weights = np.ones(len(pairs), dtype="f4")
    hosts = np.flatnonzero(solid)
    embedded = np.flatnonzero(cord & ~solid)
    if len(embedded):
        dist, nearest = cKDTree(section[hosts]).query(section[embedded], k=3)
        coupling = 1 / np.maximum(dist, 1e-5)
        coupling /= coupling.sum(axis=1, keepdims=True)
        pairs = np.vstack((pairs, np.column_stack((np.repeat(embedded, 3), hosts[nearest.ravel()]))))
        weights = np.r_[weights, coupling.ravel().astype("f4")]
    adj = csr_matrix((weights, pairs.T), shape=(n, n))
    adj = adj + adj.T
    adj.setdiag(1)
    transition = _normalize(adj)

    # Precompute S^k X. Linear graph projections can then be trained on the
    # actual tread vertices without backpropagating through millions of fixed edges.
    local = [x[path]]
    message = x
    for step in range(1, HOPS[-1] + 1):
        message = transition @ message
        if step in HOPS:
            local.append(message[path])
    region = 16 * np.digitize(depth, [.07, .20, .65]) + np.clip(((lateral + 1) * 8).astype(int), 0, 15)
    membership = csr_matrix((np.ones(n, dtype="f4"), (region, np.arange(n))), shape=(N_REGIONS, n))
    pool = _normalize(membership)
    coarse = membership @ adj @ membership.T
    coarse.setdiag(0)
    count = np.bincount(region, minlength=N_REGIONS)
    tokens = np.column_stack((pool @ x, pool @ message, np.log1p(count))).astype("f4")
    return dict(graph_local=np.stack(local, axis=1), graph_tokens=tokens,
                graph_adj=_normalize(coarse).toarray(), graph_region=region[path],
                graph_size=np.array([n, len(pairs), len(idx), len(embedded)]))
