"""
synchronization package
========================
Temporal alignment of camera and radar measurement streams.
"""

from synchronization.temporal_alignment import (
    TemporalAligner,
    SynchronizedMeasurement,
    nearest_timestamp_match,
)

__all__ = [
    "TemporalAligner",
    "SynchronizedMeasurement",
    "nearest_timestamp_match",
]
