"""Astyx loader tests (skipped when the dataset has not been fetched)."""

from __future__ import annotations

import os

import numpy as np
import pytest

ROOT = "data/raw/astyx_hires2019"
pytestmark = pytest.mark.skipif(
    not os.path.isfile(os.path.join(ROOT, "dataset.json")),
    reason="run scripts/fetch_astyx.sh first",
)


def test_frame_loads_all_modalities():
    from perception.radar.astyx import AstyxDataset

    ds = AstyxDataset(ROOT)
    assert len(ds) == 546
    fr = ds.frame(0)
    assert fr.radar.shape[1] == 5 and len(fr.radar) > 0
    assert fr.K.shape == (3, 3) and fr.T_cam_to_ref.shape == (4, 4)
    assert os.path.isfile(fr.image_path)


def test_ground_ray_roundtrip():
    """A labelled car's base projected into the image and back lands on the same ground point."""
    from perception.radar.astyx import AstyxDataset

    fr = AstyxDataset(ROOT).frame(0)
    base = np.array([20.0, 1.0, -0.5])
    uv = fr.ref_to_pixel(base)
    assert uv is not None
    back = fr.pixel_to_ground(uv[0], uv[1], ground_z=-0.5)
    assert back is not None and np.linalg.norm(back - base) < 1e-4


def test_radar_source_adapter():
    from perception.radar.astyx import AstyxRadarSource

    src = AstyxRadarSource(ROOT)
    dets = src.get_detections(0)
    assert len(dets) > 100
    assert all(d.range > 0 for d in dets)
