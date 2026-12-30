"""Standalone footprint-block estimator for projected contact fields.

The module operates on projected contact coordinates and pressure arrays
(reference or prediction). The shared pipeline in :mod:`common.block_metrics`
calls ``analyze_field`` and ``target_blocks``.

Definitions:

* contact: projected CPRESS >= 0.1 MPa (``CLIP``).
* blocks: connected regions of the projected contact area (8-connected raster pixels).
* left/center/right blocks: connected blocks sorted by centroid Y.
* chord: X-extent of the block along the pixel row nearest its mid-Y.
* mean pressure: area-weighted pixel mean and contact-node arithmetic mean
  (nodes with CPRESS >= ``CLIP``).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


CLIP = 0.1            # MPa, contact pressure threshold
PITCH = 0.25          # mm per pixel of the block metric raster
MAIN_FRACTION = 0.01  # a contact block must cover >= 1% of the contact pixels


# --------------------------------------------------------------------------- #
# rasterisation of the projected surface
# --------------------------------------------------------------------------- #
def _triangles(x, y, p, clip=CLIP):
    """Split the structured quad surface (periodic in angle) into triangles."""
    n_angle = p.shape[1]
    jn = (np.arange(n_angle) + 1) % n_angle
    p00, p01 = p[:-1, :], p[:-1, :][:, jn]
    p10, p11 = p[1:, :], p[1:, :][:, jn]
    active = (p00 >= clip) | (p01 >= clip) | (p10 >= clip) | (p11 >= clip)
    sel = np.nonzero(active)

    # gather all 4 quad corners for the active quads
    def four(arr):
        a00 = arr[:-1, :][sel]
        a01 = arr[:-1, :][:, jn][sel]
        a10 = arr[1:, :][sel]
        a11 = arr[1:, :][:, jn][sel]
        return a00, a01, a11, a10

    x00, x01, x11, x10 = four(x)
    y00, y01, y11, y10 = four(y)
    p00, p01, p11, p10 = four(p)

    def tri(ix0, ix1, ix2, iy0, iy1, iy2, ip0, ip1, ip2):
        return np.stack([np.stack([ix0, iy0, ip0], axis=-1),
                         np.stack([ix1, iy1, ip1], axis=-1),
                         np.stack([ix2, iy2, ip2], axis=-1)], axis=1)

    first = tri(x00, x01, x11, y00, y01, y11, p00, p01, p11)
    second = tri(x00, x11, x10, y00, y11, y10, p00, p11, p10)
    return np.concatenate([first, second], axis=0)


def rasterize(x, y, p, pitch=PITCH, clip=CLIP):
    """Barycentric rasterisation of projected triangles; max pressure per pixel.

    Pixel centres sit at integer multiples of ``pitch`` in physical (X, Y) mm.
    Returns ``(image, origin)`` where ``origin`` is the integer pixel index
    (col, row) of ``image[0, 0]``.
    """
    triangles = _triangles(x, y, p, clip).astype("f8")
    if not len(triangles):
        raise ValueError("No triangle reaches the contact pressure threshold")
    q = triangles.copy()
    q[:, :, :2] /= pitch
    origin = np.floor(q[:, :, :2].min(axis=(0, 1))).astype(int)
    q[:, :, :2] -= origin
    low = np.ceil(q[:, :, :2].min(axis=1)).astype(np.int64)
    high = np.floor(q[:, :, :2].max(axis=1)).astype(np.int64)
    size = np.clip(high - low + 1, 0, None)
    a, b, c = q.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    count = size.prod(axis=1)
    count[np.abs(det) < 1e-10] = 0
    face = np.repeat(np.arange(len(q)), count)
    offset = np.arange(len(face)) - (np.cumsum(count) - count)[face]
    col = low[face, 0] + offset % size[face, 0]
    row = low[face, 1] + offset // size[face, 0]
    gx = col - a[face, 0]
    gy = row - a[face, 1]
    u = (gx * ac[face, 1] - gy * ac[face, 0]) / det[face]
    v = (gy * ab[face, 0] - gx * ab[face, 1]) / det[face]
    pressure = a[face, 2] + u * ab[face, 2] + v * ac[face, 2]
    keep = ((u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
            & (pressure >= clip))
    shape = (int(high[:, 1].max()) + 1, int(high[:, 0].max()) + 1)
    image = np.zeros(shape, dtype="f4")
    np.maximum.at(image, (row[keep], col[keep]), pressure[keep])
    return image, origin


# --------------------------------------------------------------------------- #
# block metrics
# --------------------------------------------------------------------------- #
def _chord(rows, cols, origin, pitch):
    """X-extent of the block on the pixel row nearest to its mid-Y."""
    y_abs = rows + origin[1]
    y_mid = 0.5 * (y_abs.min() + y_abs.max())
    nearest = int(np.unique(y_abs)[np.argmin(np.abs(np.unique(y_abs) - y_mid))])
    sel = y_abs == nearest
    c = cols[sel] + origin[0]
    left = float(c.min() * pitch)
    right = float(c.max() * pitch)
    return left, right, float((c.max() - c.min() + 1) * pitch), float(nearest * pitch)


def analyze_field(x, y, p, pitch=PITCH, clip=CLIP):
    """Segment one footprint field into contact blocks and measure them."""
    image, origin = rasterize(x, y, p, pitch, clip)
    mask = image > 0
    labels, n_all = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(labels.ravel())[1:]
    total_pixels = int(mask.sum())
    if total_pixels == 0:
        raise ValueError("Empty footprint")

    # Contact-node mean uses the same threshold as the raster clip.
    node_on = p >= clip
    nx, ny, npres = x[node_on], y[node_on], p[node_on]
    ncol = np.rint(nx / pitch).astype(np.int64) - origin[0]
    nrow = np.rint(ny / pitch).astype(np.int64) - origin[1]
    inside = (nrow >= 0) & (nrow < image.shape[0]) & (ncol >= 0) & (ncol < image.shape[1])
    node_label = np.zeros(len(nx), dtype=np.int64)
    node_label[inside] = labels[nrow[inside], ncol[inside]]

    blocks = []
    for lid in range(1, n_all + 1):
        npx = int(sizes[lid - 1])
        if npx < MAIN_FRACTION * total_pixels:
            continue
        rows, cols = np.nonzero(labels == lid)
        xmm = (cols + origin[0]) * pitch
        ymm = (rows + origin[1]) * pitch
        chord_left, chord_right, chord, chord_y = _chord(rows, cols, origin, pitch)
        node_p = npres[node_label == lid]
        blocks.append(dict(
            label=lid,
            pixels=npx,
            area_mm2=float(npx * pitch * pitch),
            centroid_x_mm=float(xmm.mean()),
            centroid_y_mm=float(ymm.mean()),
            y_min_mm=float(ymm.min() - pitch / 2),
            y_max_mm=float(ymm.max() + pitch / 2),
            x_min_mm=float(xmm.min() - pitch / 2),
            x_max_mm=float(xmm.max() + pitch / 2),
            x_extent_mm=float((cols.max() - cols.min() + 1) * pitch),
            y_extent_mm=float((rows.max() - rows.min() + 1) * pitch),
            chord_mm=chord,
            chord_left_mm=chord_left,
            chord_right_mm=chord_right,
            chord_y_mm=chord_y,
            mean_pressure_node_mpa=float(node_p.mean()) if len(node_p) else np.nan,
            mean_pressure_pixel_mpa=float(image[rows, cols].mean()),
            n_nodes=int(len(node_p)),
        ))
    blocks.sort(key=lambda b: b["centroid_y_mm"])
    overall = dict(
        n_blocks_all=int(n_all),
        n_blocks=int(len(blocks)),
        contact_pixels=total_pixels,
        area_mm2=float(total_pixels * pitch * pitch),
        mean_pressure_pixel_mpa=float(image[mask].mean()),
        mean_pressure_node_mpa=float(npres.mean()) if len(npres) else np.nan,
        x_min_mm=float((mask.any(axis=0).nonzero()[0].min() + origin[0]) * pitch),
        x_max_mm=float((mask.any(axis=0).nonzero()[0].max() + origin[0]) * pitch),
        y_min_mm=float((mask.any(axis=1).nonzero()[0].min() + origin[1]) * pitch),
        y_max_mm=float((mask.any(axis=1).nonzero()[0].max() + origin[1]) * pitch),
    )
    return dict(blocks=blocks, overall=overall, image=image, labels=labels, origin=origin)


def target_blocks(blocks):
    """Map the sorted blocks to left / center / right following static_3d.py."""
    n = len(blocks)
    if n == 0:
        return {}
    indices = {"left": 0, "center": n // 2, "right": n - 1}
    return {side: blocks[i] for side, i in indices.items()}
