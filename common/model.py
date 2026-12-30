"""MCSM (SectionNet) and MRSM (TriangleNet) architectures for design-mode tire contact prediction."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# Contact is localized near -X. Displacement is periodic over the entire tire.
MAX_ANGLE = 40
P_KNOTS = 37
_POSITIVE = np.r_[np.arange(2, 21, 2), 23, 26, 30, 35, 40, 50, 60, np.arange(75, 181, 15)]
D_ANGLES = np.r_[-_POSITIVE[::-1], 0, _POSITIVE]
CHANNELS = 67
GRAPH_CHANNELS = 24
HOPS = 4
WIDTH = 96


def scales(data):
    y, r = data["profile"].T
    # N / (N/mm^2 * mm) gives a nominal patch length, not the FE contact length.
    nominal = float(data["force"] / (data["pressure"] * np.ptp(y)))
    return nominal, r.max()


def _envelope(y, r, locations, span):
    return (r[:, None] - (y[:, None] - locations) ** 2 / (2 * span)).max(axis=0)


def _side(y):
    return np.where(y < -1e-6, -1, 1)


def _groove_gap(y, r, arc):
    # Points across a narrow groove are close in space, but far along the meridian.
    chord = np.hypot(y[:, None] - y, r[:, None] - r)
    separated = np.abs(arc[:, None] - arc) > np.maximum(2, 1.8 * chord)
    gap = np.min(chord, where=separated, initial=12, axis=1)
    return np.exp(-gap / 2), np.exp(-gap / 6)


def features(data):
    y, r = data["profile"].T
    nominal, radius = scales(data)
    half = np.ptp(y) / 2
    side = _side(y)
    distance = half - abs(y)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(y), np.diff(r)))]
    adjacent = np.arange(len(y))[:, None] + side[:, None] * np.array([-1, 1])
    adjacent = adjacent.clip(0, len(y) - 1)
    inner_y, inner_r = data["inner"].T
    thickness = r - _envelope(inner_y, inner_r, y, 12)
    local = [abs(y) / half, distance / 100, np.exp(-distance.clip(min=0) / 5),
             (radius - r) / 10, thickness / 30, (arc[-1] - 2 * abs(arc - arc[-1] / 2)) / 300]
    dy = np.diff(y)
    net_width = np.sum(dy.clip(min=0) * (dy / np.diff(arc)) ** 4)
    tangent = np.unwrap(np.arctan2(np.diff(r), dy))
    turn = np.r_[0, -np.diff(tangent), 0]
    spacing = np.gradient(arc)
    local.extend([turn, np.log(spacing), turn / np.sqrt(spacing), *_groove_gap(y, r, arc)])
    global_values = [
        data["pressure"], nominal / 160, nominal / radius, data["force"] / 40000,
        radius / 500, half / 125, half / data["half_width"], net_width / (2 * half),
        (radius - data["rim"][0]) / half, data["rim"][1] / half, arc[-1] / (2 * half),
        (radius - inner_r.max()) / 30, np.ptp(r) / 20, *data["rubber"],
    ]
    for start, end, *_ in data["layers"]:
        local.append(np.tanh(np.minimum(abs(y) - start, end - abs(y)) / 15)
                     if start > 1 else np.tanh((end - abs(y)) / 15))

    def describe(yy, rr):
        for span in (1, 12, 60):
            local.append((_envelope(yy, rr, yy, span) - rr) / 8)
        # Follow the actual boundary, not sorted Y: opposite walls can overlap in Y.
        for j, direction in enumerate((-1, 1)):
            di = (yy[adjacent[:, j]] - yy) * side * direction
            dr = (rr[adjacent[:, j]] - rr) * direction
            length = np.hypot(di, dr)
            denom = np.maximum(length, 1e-6)
            local.extend([length / 3, di / denom, dr / denom, dr / 3])
            for step in (3, 9, 20, 45):
                at = arc + step * side * direction
                local.extend([(np.interp(at, arc, yy) - yy) * side / step,
                              (np.interp(at, arc, rr) - rr) / step])
        samples = half * np.linspace(-1, 1, 11)
        height = _envelope(yy, rr, samples, 40)
        global_values.extend((height[5:] + height[5::-1] - 2 * radius) / 20)

    describe(y, r)
    scalar = np.broadcast_to(global_values, (len(y), len(global_values)))
    x = np.column_stack([*local, scalar]).astype("f4")
    if x.shape[1] != CHANNELS:
        raise ValueError(f"Expected {CHANNELS} tread descriptors, got {x.shape[1]}")
    return x, adjacent


def angular_query(data, degrees):
    nominal, radius = scales(data)
    distance = np.deg2rad(degrees) * radius
    return (_side(data["profile"][:, 0])[:, None] * distance / (0.5 * nominal + 25) * 10).astype("f4")


def _interpolate(knots, values, at):
    right = np.searchsorted(knots, at).clip(1, len(knots) - 1)
    fraction = (at - knots[right - 1]) / (knots[right] - knots[right - 1])
    return values[:, right - 1] * (1 - fraction[:, None]) + values[:, right] * fraction[:, None]


def _dscale(data):
    nominal, _ = scales(data)
    scale = np.ones((len(D_ANGLES), 3))
    scale[:, 0] = 0.2 * nominal
    scale[:, 1] = 2.5
    scale[:, 2] = 1 + 7 * np.clip((abs(D_ANGLES) - 14) / 25, 0, 1)
    return scale


def _orient(data, displacement):
    # Rotating by 180 degrees about X swaps shoulders AND reverses rolling direction.
    negative = _side(data["profile"][:, 0]) < 0
    displacement[negative] = displacement[negative, ::-1] * (1, -1, -1)
    return displacement


def projected(data, field):
    y, r = data["profile"].T
    return (r[:, None] * np.sin(data["angle"]) - field[..., 3],
            y[:, None] + field[..., 2])


def nodal_area(x, y):
    # Signed projected quad area; a folded groove must not be counted twice.
    a = ((x[1:, 1:] - x[:-1, :-1]) * (y[1:, :-1] - y[:-1, 1:]) -
         (y[1:, 1:] - y[:-1, :-1]) * (x[1:, :-1] - x[:-1, 1:])) / 8
    weights = np.zeros_like(x)
    for i in (0, 1):
        for j in (0, 1):
            weights[i:i + len(a), j:j + a.shape[1]] += a
    return weights


class Section(NamedTuple):
    local: torch.Tensor
    tokens: torch.Tensor
    adj: torch.Tensor
    region: torch.Tensor


def network_inputs(data):
    missing = [key for key in ("graph_local", "graph_tokens", "graph_adj", "graph_region", "graph_rubber") if key not in data]
    if missing:
        raise ValueError(f"Missing section-graph arrays: {missing}")
    local = np.ascontiguousarray(data["graph_local"], dtype="f4")
    tokens = np.ascontiguousarray(data["graph_tokens"], dtype="f4")
    if local.ndim != 3 or local.shape[1:] != (HOPS, GRAPH_CHANNELS):
        raise ValueError(f"Expected graph_local shape (N_t, {HOPS}, {GRAPH_CHANNELS}), got {local.shape}")
    if tokens.ndim != 2 or tokens.shape[1] != 2 * GRAPH_CHANNELS + 1:
        raise ValueError(f"Expected graph_tokens shape (64, {2 * GRAPH_CHANNELS + 1}), got {tokens.shape}")
    if local.shape[0] != len(data["profile"]):
        raise ValueError("Graph and tread profile lengths differ")
    section = Section(torch.from_numpy(local),
                      torch.from_numpy(tokens[None]),
                      torch.from_numpy(np.ascontiguousarray(data["graph_adj"], dtype="f4")[None]),
                      torch.from_numpy(data["graph_region"]).long())
    x, adjacent = features({**data, "rubber": data["graph_rubber"]})
    return torch.from_numpy(x), torch.from_numpy(adjacent), section


def _sample_curve(raw, index):
    q = index.clamp(0, raw.shape[1] - 1)
    left = q.long().clamp_max(raw.shape[1] - 2)
    return torch.lerp(raw.gather(1, left), raw.gather(1, left + 1), q - left)


class MeridianBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(CHANNELS))
        self.register_buffer("scale", torch.ones(CHANNELS))
        self.register_buffer("grid", torch.arange(P_KNOTS) / 10)
        self.encode = nn.Sequential(nn.Linear(CHANNELS, WIDTH), nn.SiLU(),
                                    nn.Linear(WIDTH, WIDTH), nn.SiLU())
        self.message = nn.Linear(WIDTH, WIDTH // 2)
        self.mix = nn.Sequential(nn.Linear(WIDTH * 2, WIDTH), nn.SiLU(),
                                 nn.Linear(WIDTH, WIDTH), nn.SiLU())
        self.pressure = nn.Linear(WIDTH, P_KNOTS + 2)
        self.asymmetry = nn.Linear(WIDTH, P_KNOTS)
        self.movement = nn.Linear(WIDTH, len(D_ANGLES) * 3)

    def surface(self, x, adjacent):
        hidden = self.encode(((x - self.mean) / self.scale).clamp(-5, 5))
        neighbor = self.message(hidden).index_select(0, adjacent.flatten()).reshape(len(x), -1)
        return hidden + self.mix(torch.cat([hidden, neighbor], dim=1))

    def decode(self, hidden, query, refinement=None):
        knots = self.pressure(hidden)
        even = (knots[:, :1] + knots[:, 1:2] * self.grid + knots[:, 2:]
                + 0.55 - 0.9 * F.relu(self.grid - 0.45))
        odd = 0.2 * self.grid * self.asymmetry(hidden)
        raw = torch.cat([(even - odd)[:, 1:].flip(1), even + odd], dim=1)
        logits = _sample_curve(raw, query + P_KNOTS - 1)
        if refinement is not None:
            # Twice the angular resolution around road contact, tapered to the coarse curve.
            center = refinement.shape[1] // 2
            window = (center - 2 * query.abs()).clamp(0, 1)
            logits = logits + window * _sample_curve(refinement, 2 * query + center)
        pressure = F.softplus(logits, beta=12) * (query.abs() <= P_KNOTS - 1)
        movement = self.movement(hidden).reshape(len(hidden), len(D_ANGLES), 3)
        return pressure, movement


class SectionNet(nn.Module):
    """MCSM: multi-hop section features, region graph propagation and global self-attention."""
    requires_graph = True
    requires_remesh = False

    def __init__(self):
        super().__init__()
        self.base = MeridianBackbone()
        self.register_buffer("local_mean", torch.zeros(HOPS, GRAPH_CHANNELS))
        self.register_buffer("local_scale", torch.ones(HOPS, GRAPH_CHANNELS))
        self.register_buffer("region_mean", torch.zeros(2 * GRAPH_CHANNELS + 1))
        self.register_buffer("region_scale", torch.ones(2 * GRAPH_CHANNELS + 1))
        self.local = nn.Sequential(nn.Linear(GRAPH_CHANNELS * HOPS, 48), nn.SiLU(),
                                   nn.Linear(48, 32), nn.SiLU())
        self.regions = nn.Sequential(nn.Linear(2 * GRAPH_CHANNELS + 1, 32), nn.SiLU())
        self.mix = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 32))
        self.norm = nn.LayerNorm(32)
        self.attention = nn.MultiheadAttention(32, 4, batch_first=True)
        self.fusion = nn.Sequential(nn.Linear(WIDTH + 64, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH))
        self.refine = nn.Sequential(nn.Linear(WIDTH + 32, 64), nn.SiLU(), nn.Linear(64, 65))
        for branch in (self.fusion, self.refine):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def forward(self, x, adjacent, query, section):
        if section is None:
            raise ValueError("Missing section graph for MCSM/MRSM")
        h = self.base.surface(x, adjacent)
        local = (section.local - self.local_mean) / self.local_scale
        local = self.local(local.clamp(-6, 6).flatten(1))
        empty = section.tokens[..., -1] == 0
        token = self.regions(((section.tokens - self.region_mean) / self.region_scale).clamp(-6, 6))
        neighbors = torch.bmm(section.adj, token)
        token = self.norm(token + self.mix(torch.cat((token, neighbors), dim=-1)))
        global_info, _ = self.attention(token, token, token, key_padding_mask=empty, need_weights=False)
        context = (token + global_info).flatten(0, 1).index_select(0, section.region)
        h = h + self.fusion(torch.cat((h, local, context), dim=1))
        fine = self.refine(torch.cat((h, local), dim=1))
        return self.base.decode(h, query, fine)


class TriangleNet(SectionNet):
    """MRSM: MCSM on the canonical triangular remeshed section."""
    requires_remesh = True


# Paper names for the two original architectures (checkpoint architecture strings are preserved).
MCSM = SectionNet
MRSM = TriangleNet

_EXPECTED_CONFIG = {"channels": CHANNELS, "width": WIDTH, "graph_channels": GRAPH_CHANNELS, "hops": HOPS}
_ARCHITECTURES = {"SectionNet": SectionNet, "TriangleNet": TriangleNet}


def load_model(path: Path):
    """Load a checkpoint matching the fixed MCSM/MRSM architecture; extra metadata is ignored."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    architecture = saved.get("architecture")
    if architecture not in _ARCHITECTURES:
        raise ValueError(f"Unsupported checkpoint architecture: {architecture!r}")
    config = dict(saved.get("config", {}))
    for key, expected in _EXPECTED_CONFIG.items():
        if config.get(key) != expected:
            raise ValueError(f"Unsupported checkpoint config: {key}={config.get(key)!r}, expected {expected!r}")
    net = _ARCHITECTURES[architecture]()
    net.load_state_dict(saved["state"])
    return net.eval()
