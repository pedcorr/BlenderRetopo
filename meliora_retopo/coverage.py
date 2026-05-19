"""Step 4 — Fibonacci sphere coverage with blind-spot resolution.

A face is "covered" if at least one virtual scanner can see it
(positive dot product between the face normal and the vector toward
the scanner). Anything uncovered after the base Fibonacci pass gets
its own custom-aimed scanner added. The output is the union of base
positions and the blind-spot additions.

The verify pass is vectorized with numpy: an O(samples * scanners)
naive double loop becomes one matmul, which is the difference between
"workable" and "Blender appears frozen" on a 200k-face sculpt.
"""

from __future__ import annotations

import math
from typing import Sequence

from . import constants
from .logging_setup import get_logger

_log = get_logger("coverage")


def fibonacci_sphere_positions(obj, n: int = constants.FIBONACCI_BASE_POSITIONS):
    """Return ``n`` near-uniformly distributed positions on a sphere
    around ``obj``."""
    from mathutils import Vector  # type: ignore

    n = max(1, int(n))
    golden = (1.0 + 5.0 ** 0.5) / 2.0
    radius = max(obj.dimensions) * constants.SCANNER_RADIUS_MULTIPLIER
    center = obj.location

    positions: list = []
    for i in range(n):
        theta = 2.0 * math.pi * i / golden
        phi = math.acos(1.0 - 2.0 * (i + 0.5) / n)
        x = math.sin(phi) * math.cos(theta)
        y = math.sin(phi) * math.sin(theta)
        z = math.cos(phi)
        positions.append(center + Vector((x, y, z)) * radius)
    return positions


def verify_coverage(obj, samples: Sequence, scanner_positions: Sequence) -> set[int]:
    """Return the set of face indices not visible to any scanner.

    Sets each uncovered sample's ``occluded`` flag to True so downstream
    classifiers can downweight the uncovered region.
    """
    import numpy as np

    if not samples:
        return set()

    if not scanner_positions:
        for s in samples:
            s.occluded = True
        return {s.face_index for s in samples}

    sample_positions = np.array(
        [[s.position.x, s.position.y, s.position.z] for s in samples],
        dtype=np.float64,
    )
    sample_normals = np.array(
        [[s.normal.x, s.normal.y, s.normal.z] for s in samples],
        dtype=np.float64,
    )
    scanners = np.array(
        [[p.x, p.y, p.z] for p in scanner_positions], dtype=np.float64
    )

    # (S, K, 3) directions from each sample to each scanner.
    to_scanners = scanners[None, :, :] - sample_positions[:, None, :]
    norms = np.linalg.norm(to_scanners, axis=2, keepdims=True)
    norms[norms == 0.0] = 1.0
    to_scanners /= norms

    # dot products: (S, K)
    dots = np.einsum("sij,sj->si", to_scanners, sample_normals)
    visible_mask = (dots > constants.SCANNER_VISIBILITY_DOT).any(axis=1)

    uncovered: set[int] = set()
    for idx, s in enumerate(samples):
        if not visible_mask[idx]:
            s.occluded = True
            uncovered.add(s.face_index)

    if uncovered:
        _log.info(
            "Coverage pass: %d/%d faces uncovered after %d scanners.",
            len(uncovered),
            len(samples),
            len(scanner_positions),
        )
    return uncovered


def resolve_blind_spots(
    obj,
    uncovered_faces: set[int],
    existing_positions: Sequence,
):
    """Add custom scanner positions for each uncovered face.

    Each new scanner sits along the face normal at the sphere radius.
    Positions too close to one already in ``existing_positions`` are
    skipped to avoid duplicating coverage.
    """
    from mathutils import Vector  # type: ignore

    mesh = obj.data
    mw = obj.matrix_world
    mw3 = mw.to_3x3().normalized()
    radius = max(obj.dimensions) * constants.SCANNER_RADIUS_MULTIPLIER
    min_gap = radius * constants.BLIND_SPOT_MIN_DIST_RATIO

    additional: list = []
    for face_idx in uncovered_faces:
        try:
            face = mesh.polygons[face_idx]
        except IndexError:
            continue
        normal = (mw3 @ face.normal).normalized()
        center = mw @ face.center
        pos = center + normal * radius
        if all(
            (pos - p).length > min_gap
            for p in list(existing_positions) + additional
        ):
            additional.append(pos)
    return additional


def run_coverage_pass(
    obj, samples: Sequence, base_count: int = constants.FIBONACCI_BASE_POSITIONS
):
    """Convenience driver — base scan + blind spot resolution in one call."""
    positions = fibonacci_sphere_positions(obj, base_count)
    uncovered = verify_coverage(obj, samples, positions)
    additional = resolve_blind_spots(obj, uncovered, positions)
    if additional:
        _log.info(
            "Coverage pass: added %d blind-spot scanners.", len(additional)
        )
    return positions + additional
