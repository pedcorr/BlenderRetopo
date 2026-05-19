"""Step 7 — medial axis extraction and bend point detection.

Slices the part's bounding interval along its principal axis, takes
the per-slice centroid as a medial vertex, then runs angle-of-bend
detection to surface joints. Transport frames are computed via the
field module so the rotation correction step can reuse them.
"""

from __future__ import annotations

import math
from typing import Sequence

from . import constants
from .classifier import PartStats
from .field import parallel_transport_frames
from .logging_setup import get_logger

_log = get_logger("medial")


def extract_medial_axis(
    stats: PartStats, num_slices: int = constants.MEDIAL_AXIS_SLICES
):
    """Curved spine through the part — one vertex per non-empty slice."""
    import numpy as np
    from mathutils import Vector  # type: ignore

    if not stats.samples:
        return []

    positions = np.array(
        [[s.position.x, s.position.y, s.position.z] for s in stats.samples],
        dtype=np.float64,
    )
    axis = np.array(
        [stats.long_axis.x, stats.long_axis.y, stats.long_axis.z],
        dtype=np.float64,
    )
    axis_norm = np.linalg.norm(axis)
    if axis_norm < constants.EPSILON:
        return [stats.centroid.copy()]
    axis /= axis_norm

    proj = positions.dot(axis)
    p_min, p_max = float(proj.min()), float(proj.max())
    width = (p_max - p_min) / max(1, num_slices)
    if width <= constants.EPSILON:
        return [stats.centroid.copy()]

    medial: list = []
    for i in range(num_slices):
        lo = p_min + i * width
        hi = p_min + (i + 1) * width
        # The last slice uses <= so that samples at exactly p_max (e.g. the far
        # end cap of a cylinder) are included.  Using strict < throughout leaves
        # the extremal sample unrepresented, producing a truncated medial axis
        # whose spine_dir misses one end of the part.
        if i == num_slices - 1:
            mask = (proj >= lo) & (proj <= hi)
        else:
            mask = (proj >= lo) & (proj < hi)
        if mask.sum() > 0:
            pt = positions[mask].mean(axis=0)
            medial.append(Vector((float(pt[0]), float(pt[1]), float(pt[2]))))

    if not medial:
        medial.append(stats.centroid.copy())
        return medial

    # PCA axis sign is arbitrary — the slices may run "high Z → low Z".
    # Reverse so medial_axis[0] is always the low-Z extremum, giving
    # align_template_to_part a consistent spine_dir that points upward.
    # Without this, parts whose PCA returned a downward axis get placed
    # upside-down (BOUND_bottom lands at the physical top of the part).
    if len(medial) >= 2 and medial[0].z > medial[-1].z:
        medial.reverse()

    return medial


def detect_bend_points(
    stats: PartStats,
    medial_axis: Sequence,
    threshold: float = constants.BEND_POINT_THRESHOLD,
):
    """Return ``(position, angle)`` for every interior medial vertex
    whose direction change exceeds ``threshold`` radians."""
    bends: list = []
    if len(medial_axis) < 3:
        return bends

    for i in range(1, len(medial_axis) - 1):
        prev_vec = (medial_axis[i] - medial_axis[i - 1])
        curr_vec = (medial_axis[i + 1] - medial_axis[i])
        if prev_vec.length < constants.EPSILON or curr_vec.length < constants.EPSILON:
            continue
        prev_n = prev_vec.normalized()
        curr_n = curr_vec.normalized()
        dot = max(-1.0, min(1.0, prev_n.dot(curr_n)))
        angle = math.acos(dot)
        if angle > threshold:
            bends.append((medial_axis[i].copy(), angle))
    return bends


def compute_transport_frames(stats: PartStats, medial_axis: Sequence):
    """Compute Bishop-style transport frames seeded with the part's mid axis."""
    return parallel_transport_frames(medial_axis, stats.mid_axis)
