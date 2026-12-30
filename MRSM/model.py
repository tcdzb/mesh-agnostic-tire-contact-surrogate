"""MRSM — Meshless Remesh Surrogate Model (paper name; internal version v8).

The implementation lives in :mod:`common.model` as ``TriangleNet``; checkpoints keep
the original architecture string so local paper weights load unchanged.
"""

from common.model import MRSM, TriangleNet, features, load_model, network_inputs

__all__ = ["MRSM", "TriangleNet", "features", "load_model", "network_inputs"]
