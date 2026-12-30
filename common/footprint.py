"""Project deformed tire faces into the road plane, keeping the actual grooves."""

import numpy as np
from scipy.ndimage import find_objects, label

from .mesh import CLIP
from .model import projected


PITCH = 0.5  # mm per pixel; fixed for reference and prediction.
# Optional height band above the road plane. `None` keeps every CPRESS-bearing
# surface; a float keeps only surface that can actually touch the road.
CONTACT_BAND = None


# A rigid lateral shift of the whole tyre is an assembly artefact of the FE model;
# the surrogate has no offset input, so such a case cannot be reproduced.
LATERAL_TOLERANCE = 1.0  # mm


def reference_without_frame_offset(data, field, tolerance=LATERAL_TOLERANCE):
    """Return the reference field with a rigid lateral assembly offset removed.

    Only offsets above `tolerance` are removed; ordinary cases keep their fields
    untouched. The returned offset is recorded for reporting.
    """
    offset = float(np.median(field[..., 2]))
    if abs(offset) <= tolerance:
        return field, 0.0
    shifted = field.copy()
    shifted[..., 2] -= offset
    return shifted, offset


def road_level(data, field):
    """Height of the road plane, robust to a few mis-placed contact nodes.

    The lowest percentile of loaded nodes defines the plane; using the single
    minimum would let one badly predicted node hide the whole footprint.
    """
    z = -data["profile"][:, 1, None] * np.cos(data["angle"]) + field[..., 1]
    active = field[..., 0] >= CLIP
    if not active.any():
        raise ValueError(f"No footprint above {CLIP} MPa")
    return np.percentile(z[active], 2)


def contact_height(data, field):
    """Clearance of every tread node above the road plane (mm)."""
    z = -data["profile"][:, 1, None] * np.cos(data["angle"]) + field[..., 1]
    return z - road_level(data, field)


def groove_nodes(data, slope=0.7):
    """Boolean mask of tread nodes on groove walls rather than on road-facing ribs.

    A node faces the road when its meridian tangent is mostly lateral; a groove
    wall has a tangent that is mostly radial (normal pointing sideways). The mask
    depends only on the initial profile, so it is identical for the reference and
    for the prediction. Squeezed groove walls still carry CPRESS, but that contact
    is between two tread surfaces, not against the road.
    """
    y, r = data["profile"].T
    norm = np.hypot(np.gradient(y), np.gradient(r))
    radial_tangent = np.gradient(r) / np.maximum(norm, 1e-9)
    return np.abs(radial_tangent) > slope


def _triangles(data, field, band=CONTACT_BAND, grooves=None):
    x, y = projected(data, field)
    p = field[..., 0]
    active = p >= CLIP
    if band is not None:
        active &= contact_height(data, field) <= band
    if grooves is not None:
        # Drop groove contact from the road footprint; the squeezed groove
        # walls still carry CPRESS but they are not road contact.
        active &= ~grooves[:, None]
    rows, cols = np.where(active[:-1, :-1] | active[1:, :-1] |
                          active[:-1, 1:] | active[1:, 1:])
    if not len(rows):
        raise ValueError(f"No footprint above {CLIP} MPa within {band} mm of the road")
    vertices = np.stack((x / PITCH, y / PITCH, p), axis=-1)
    quads = vertices[rows[:, None] + [0, 0, 1, 1], cols[:, None] + [0, 1, 1, 0]]
    return quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)


def _raster(triangles, origin, shape):
    # Barycentric interpolation within existing faces, never across missing cells.
    triangles[:, :, :2] -= origin
    low = np.ceil(triangles[:, :, :2].min(axis=1)).astype(int)
    high = np.floor(triangles[:, :, :2].max(axis=1)).astype(int)
    a, b, c = triangles.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    size = (high - low + 1).clip(min=0)
    count = size.prod(axis=1)
    count[abs(det) < 1e-10] = 0
    face = np.repeat(np.arange(len(triangles)), count)
    offset = np.arange(len(face)) - (np.cumsum(count) - count)[face]
    col = low[face, 0] + offset % size[face, 0]
    row = low[face, 1] + offset // size[face, 0]
    x, y = col - a[face, 0], row - a[face, 1]
    u = (x * ac[face, 1] - y * ac[face, 0]) / det[face]
    v = (y * ab[face, 0] - x * ab[face, 1]) / det[face]
    pressure = a[face, 2] + u * ab[face, 2] + v * ac[face, 2]
    keep = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8) & (pressure >= CLIP)
    image = np.zeros(shape, dtype="f4")
    np.maximum.at(image, (row[keep], col[keep]), pressure[keep])
    if not image.any():
        raise ValueError("No projected contact pixels")
    return image


def footprints(data, fields, band=CONTACT_BAND, grooves=None):
    return aligned_footprints({name: (data, value) for name, value in fields.items()}, band, grooves)


def aligned_footprints(surfaces, band=CONTACT_BAND, grooves=None):
    """Rasterize different meshes on exactly the same physical pixel lattice."""
    triangles = {name: _triangles(data, value, band, grooves) for name, (data, value) in surfaces.items()}
    lo = np.floor([t[:, :, :2].min(axis=(0, 1)) for t in triangles.values()]).min(axis=0)
    hi = np.ceil([t[:, :, :2].max(axis=(0, 1)) for t in triangles.values()]).max(axis=0)
    shape = (hi - lo + 1).astype(int)[::-1]
    extent = np.array([lo[0] - 0.5, hi[0] + 0.5, lo[1] - 0.5, hi[1] + 0.5]) * PITCH
    return {k: _raster(t, lo, shape) for k, t in triangles.items()}, extent


def dimensions(image, extent, profile):
    rows, cols = np.nonzero(image)
    y = extent[2] + (rows + 0.5) * PITCH
    half = np.ptp(profile[:, 0]) / 2
    components, count = label(image > 0, structure=np.ones((3, 3)))
    sizes = np.bincount(components.ravel())[1:]
    main = np.flatnonzero(sizes >= 0.01 * len(rows))
    result = {
        "area_mm2": float(len(rows) * PITCH**2),
        "length_mm": float((np.ptp(cols) + 1) * PITCH),
        "width_mm": float((np.ptp(rows) + 1) * PITCH),
        "regions": int(count),
        "regions_ge_1pct": len(main),
    }
    # Never substitute a fragment for the center rib when topology changes.
    rib_lengths = [None] * 3
    if len(main) == 5:
        centers = np.bincount(components[rows, cols], weights=rows)[1:] / sizes
        ordered = main[np.argsort(centers[main])]
        boxes = find_objects(components)
        spans = [boxes[i][1] for i in ordered[[0, 2, 4]]]
        rib_lengths = [(s.stop - s.start) * PITCH for s in spans]
    for key, length in zip(("left", "center", "right"), rib_lengths):
        result[f"{key}_rib_mm"] = length
    for key, zone in [("left", y <= -0.7 * half), ("center", abs(y) <= 0.2 * half),
                      ("right", y >= 0.7 * half)]:
        result[f"{key}_zone_mm"] = float((np.ptp(cols[zone]) + 1) * PITCH) if zone.any() else None
    return result
