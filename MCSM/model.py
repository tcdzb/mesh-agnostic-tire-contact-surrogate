"""MCSM — Mesh-Conditioned Surrogate Model (paper name; internal version v7).

The implementation lives in :mod:`common.model` as ``SectionNet``; checkpoints keep
the original architecture string so local paper weights load unchanged.
"""

from common.model import MCSM, SectionNet, features, load_model, network_inputs

__all__ = ["MCSM", "SectionNet", "features", "load_model", "network_inputs"]
