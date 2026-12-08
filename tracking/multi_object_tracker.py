"""
tracking/multi_object_tracker.py

MultiObjectTracker maintains a dict of Track objects keyed by stable
object_id.  Camera track_ids are used as the primary anchor; radar-only
objects receive synthetic IDs from the fusion engine.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from fusion.ekf import SourceStatus
from fusion.fusion_engine import FusedObjectState
from tracking.track import Track


class MultiObjectTracker:
    """
    Maintains the lifecycle of all tracked objects.

    The tracker ingests ``FusedObjectState`` objects produced by
    ``FusionEngine.step()`` and keeps ``Track`` records up-to-date.

    Parameters
    ----------
    max_age       : frames a track can coast (prediction-only) before removal
    min_hits      : frames before a new track is confirmed
    min_confidence: track pruned below this confidence
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        min_confidence: float = 0.1,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.min_confidence = min_confidence

        self._tracks: Dict[int, Track] = {}
        self._active_ids: set = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        fused_states: Sequence[FusedObjectState],
        timestamp: float,
    ) -> List[Track]:
        """
        Synchronise Track objects with the latest FusedObjectState list.

        New objects are spawned; existing ones are updated; objects absent
        from *fused_states* are marked as missed and eventually deactivated.

        Returns
        -------
        list of currently active (and confirmed) Track objects
        """
        seen_ids: set = set()

        for fs in fused_states:
            oid = fs.object_id
            seen_ids.add(oid)

            if oid not in self._tracks:
                # Spawn new track
                trk = Track(
                    object_id=oid,
                    class_id=fs.class_id,
                    confidence=fs.track_confidence,
                    initial_position=fs.position,
                    initial_velocity=fs.velocity,
                    timestamp=timestamp,
                )
                trk._min_hits = self.min_hits
                trk._max_age = self.max_age
                self._tracks[oid] = trk

            trk = self._tracks[oid]
            trk.update_position(
                position=fs.position,
                velocity=fs.velocity,
                timestamp=timestamp,
                source=fs.source,
                confidence=fs.track_confidence,
                range_m=fs.range,
            )

        # Mark absent tracks as missed
        for oid in list(self._tracks.keys()):
            if oid not in seen_ids:
                self._tracks[oid].mark_missed()

        # Prune dead tracks
        dead = [
            oid
            for oid, trk in self._tracks.items()
            if not trk.is_active() or trk.confidence < self.min_confidence
        ]
        for oid in dead:
            del self._tracks[oid]

        # Update active-id set
        self._active_ids = set(self._tracks.keys())

        # Return confirmed active tracks
        return [
            trk
            for trk in self._tracks.values()
            if trk.is_active()
        ]

    def get_track(self, object_id: int) -> Optional[Track]:
        """Return a single Track by ID, or None."""
        return self._tracks.get(object_id)

    @property
    def active_tracks(self) -> List[Track]:
        """All currently active Track objects (confirmed + tentative)."""
        return [t for t in self._tracks.values() if t.is_active()]

    @property
    def confirmed_tracks(self) -> List[Track]:
        """Only confirmed (min_hits reached) active Track objects."""
        return [t for t in self._tracks.values() if t.is_active() and t.is_confirmed]

    def reset(self) -> None:
        """Clear all tracks."""
        self._tracks.clear()
        self._active_ids.clear()

    def __len__(self) -> int:
        return len(self._tracks)

    def __repr__(self) -> str:
        return f"MultiObjectTracker(active={len(self._tracks)} tracks)"
