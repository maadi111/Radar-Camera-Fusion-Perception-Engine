"""
tracking/track.py

Single-object track container.  The EKF lives in fusion/ekf.py;
this class is a lightweight state record consumed by the visualiser
and evaluation modules.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

from fusion.ekf import SourceStatus


class Track:
    """
    Represents one tracked object across time.

    Parameters
    ----------
    object_id  : stable global track identifier
    class_id   : semantic class (0 = car, 1 = pedestrian, …)
    confidence : initial detection confidence in [0, 1]
    """

    def __init__(
        self,
        object_id: int,
        class_id: int = 0,
        confidence: float = 1.0,
        initial_position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        initial_velocity: Tuple[float, float] = (0.0, 0.0),
        timestamp: float = 0.0,
    ) -> None:
        self.object_id: int = object_id
        self.class_id: int = class_id
        self.confidence: float = confidence

        # Spatial state
        self.position: Tuple[float, float, float] = initial_position
        self.velocity: Tuple[float, float] = initial_velocity
        self.range: float = 0.0
        self.predicted_position: Tuple[float, float, float] = initial_position

        # Source
        self.state_source: SourceStatus = SourceStatus.PREDICTION_ONLY

        # History
        self.trajectory: List[Tuple[float, float, float]] = [
            (timestamp, initial_position[0], initial_position[1])
        ]

        # Lifecycle
        self.track_age: int = 0
        self.last_update_time: float = timestamp
        self._miss_count: int = 0  # consecutive frames with no measurement
        self._hit_count: int = 1   # consecutive frames with a measurement

        # Confirmation: track is tentative until hit_count >= min_hits
        self.is_confirmed: bool = False
        self._min_hits: int = 3
        self._max_age: int = 30

    # ------------------------------------------------------------------
    # State updates
    # ------------------------------------------------------------------

    def update_position(
        self,
        position: Tuple[float, float, float],
        velocity: Tuple[float, float],
        timestamp: float,
        source: SourceStatus,
        confidence: Optional[float] = None,
        range_m: float = 0.0,
    ) -> None:
        """
        Update track with new fused position.

        Parameters
        ----------
        position  : (x, y, z) world-plane coordinates
        velocity  : (vx, vy)
        timestamp : measurement time
        source    : which sensor(s) contributed
        confidence: optional updated confidence value
        range_m   : Euclidean range from sensor origin
        """
        self.position = position
        self.predicted_position = (
            position[0] + velocity[0] * 0.1,  # crude 100 ms lookahead
            position[1] + velocity[1] * 0.1,
            position[2],
        )
        self.velocity = velocity
        self.last_update_time = timestamp
        self.state_source = source
        self.range = range_m
        self.track_age += 1
        self._miss_count = 0
        self._hit_count += 1
        if self._hit_count >= self._min_hits:
            self.is_confirmed = True
        if confidence is not None:
            self.confidence = float(confidence)

        self.trajectory.append((timestamp, position[0], position[1]))
        if len(self.trajectory) > 500:
            self.trajectory = self.trajectory[-500:]

    def update_source(self, source: SourceStatus) -> None:
        """Update the sensor-source tag without changing position."""
        self.state_source = source

    def mark_missed(self) -> None:
        """Record that no measurement arrived this frame."""
        self._miss_count += 1
        self.state_source = SourceStatus.PREDICTION_ONLY
        self.track_age += 1
        # Decay confidence when coasting
        self.confidence = max(0.0, self.confidence * 0.9)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def is_active(self) -> bool:
        """
        Return True if this track should still be maintained.

        A track becomes inactive when it has been missed for more than
        *_max_age* consecutive frames.
        """
        return self._miss_count <= self._max_age

    def __repr__(self) -> str:
        src = self.state_source.name if self.state_source else "UNKNOWN"
        return (
            f"Track(id={self.object_id}, cls={self.class_id}, "
            f"pos={self.position}, age={self.track_age}, src={src})"
        )
