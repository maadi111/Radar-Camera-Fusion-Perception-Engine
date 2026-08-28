"""
fusion/__init__.py
Re-exports the SourceStatus enum from ekf.py so callers can do:
    from fusion import SourceStatus
"""

from fusion.ekf import SourceStatus  # noqa: F401

__all__ = ["SourceStatus"]
