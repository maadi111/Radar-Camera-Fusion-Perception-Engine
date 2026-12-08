"""
association package
====================
Data association between camera tracks and radar detections.
"""

from association.gating import SpatialGate, ellipsoid_gate
from association.cost_matrix import CostMatrixBuilder
from association.hungarian import HungarianAssociation, AssociationResult

__all__ = [
    "SpatialGate",
    "ellipsoid_gate",
    "CostMatrixBuilder",
    "HungarianAssociation",
    "AssociationResult",
]
