"""
perception.radar
================
Radar perception sub-package.

The *only* file a hardware integrator must modify is ``data_source.py``.
Everything else (processor, detector, fusion) remains unchanged.
"""

from perception.radar.data_source import RadarDataSource, RadarDetection
from perception.radar.synthetic import SyntheticRadarSource
from perception.radar.detector import RadarCFARDetector

__all__ = [
    "RadarDataSource",
    "RadarDetection",
    "SyntheticRadarSource",
    "RadarCFARDetector",
]
