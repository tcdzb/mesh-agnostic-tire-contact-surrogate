"""Model loading and mesh-format-aware ensemble prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .model import (D_ANGLES, MAX_ANGLE, Section, _dscale, _interpolate, _orient, angular_query, load_model,
                    network_inputs)

ARCHITECTURE_BY_MODEL = {"MCSM": "SectionNet", "MRSM": "TriangleNet"}


def resolve_device(device=None):
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_ensemble(checkpoints, model="MCSM"):
    """Load design-mode checkpoint(s) and verify they match the requested paper model.

    ``checkpoints`` may be a directory containing ``design-*.pt`` files or a single
    ``.pt`` checkpoint. Weights are not distributed with this repository.
    """
    model = str(model).upper()
    if model not in ARCHITECTURE_BY_MODEL:
        raise ValueError(f"model must be one of {sorted(ARCHITECTURE_BY_MODEL)}, got {model!r}")
    path = Path(checkpoints)
    if path.is_dir():
        paths = sorted(path.glob("design-*.pt"))
        if not paths:
            raise FileNotFoundError(f"No design-*.pt checkpoints in {path}")
        nets = [load_model(item) for item in paths]
    elif path.is_file():
        nets = [load_model(path)]
    else:
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
    expected = ARCHITECTURE_BY_MODEL[model]
    for net in nets:
        if type(net).__name__ != expected:
            raise ValueError(f"{model} expects {expected} checkpoints, got {type(net).__name__}")
    return [net.eval() for net in nets]


@torch.inference_mode()
def predict(data, models, device=None):
    if not models:
        raise ValueError("No models supplied")
    if any(net.requires_remesh != ("mesh_s" in data) for net in models):
        raise ValueError("MRSM checkpoints require remeshed triangular inputs (with 'mesh_s'); "
                         "MCSM checkpoints require original mixed-mesh inputs (without 'mesh_s')")
    device = None if device is None else torch.device(device)
    degrees = np.rad2deg(data["angle"])
    contact = abs(degrees) <= MAX_ANGLE + 1e-6
    query = torch.from_numpy(angular_query(data, degrees[contact]))
    if device is not None:
        query = query.to(device)
        models = [net.to(device) for net in models]
    result = np.zeros((len(data["profile"]), len(degrees), 4))
    x, adjacent, section = network_inputs(data)
    if device is not None:
        x, adjacent = x.to(device), adjacent.to(device)
        section = Section(*(t.to(device) for t in section))
    for net in models:
        p, u = net(x, adjacent, query, section)
        p, u = p.cpu().numpy(), u.cpu().numpy()
        result[:, contact, 0] += p * data["pressure"]
        moved = _orient(data, u * _dscale(data))
        result[..., 1:] += _interpolate(D_ANGLES, moved, degrees)
    result /= len(models)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite model prediction")
    return result
