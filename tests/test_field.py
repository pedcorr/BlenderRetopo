"""Unit tests for ``meliora_retopo.field`` — the pure-Python math layer.

Three transport-frame regimes per the spec testing checkpoints:
    * straight line   → zero accumulated twist
    * 90-degree bend  → smooth single rotation
    * helix           → consistent propagation, no flip
"""

from __future__ import annotations

import math

import pytest
from mathutils import Vector

from meliora_retopo import field


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _almost(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) < tol


def _frames_orthonormal(frames):
    for pos, t, n, b in frames:
        assert _almost(t.length, 1.0, 1e-5), "tangent not unit length"
        assert _almost(n.length, 1.0, 1e-5), "normal not unit length"
        assert _almost(b.length, 1.0, 1e-5), "binormal not unit length"
        assert _almost(t.dot(n), 0.0, 1e-5), "tangent ⟂ normal failed"
        assert _almost(t.dot(b), 0.0, 1e-5), "tangent ⟂ binormal failed"
        assert _almost(n.dot(b), 0.0, 1e-5), "normal ⟂ binormal failed"


# ---------------------------------------------------------------------------
# parallel_transport_frames
# ---------------------------------------------------------------------------


def test_transport_frames_empty():
    assert field.parallel_transport_frames([Vector((0, 0, 0))], Vector((1, 0, 0))) == []


def test_transport_frames_straight_line_zero_twist():
    axis = [Vector((0, 0, z)) for z in (0.0, 0.5, 1.0, 1.5, 2.0)]
    initial = Vector((1.0, 0.0, 0.0))
    frames = field.parallel_transport_frames(axis, initial)
    assert len(frames) == len(axis)
    _frames_orthonormal(frames)

    # Every normal should remain aligned with the initial normal since
    # the tangent never changes — Bishop frames accumulate no twist.
    for _pos, _t, n, _b in frames:
        assert _almost(n.dot(initial), 1.0, 1e-5), f"unexpected twist in straight axis: {n}"


def test_transport_frames_90_degree_bend():
    # L-shape: go up Z, then over +X.
    axis = [
        Vector((0, 0, 0)),
        Vector((0, 0, 1)),
        Vector((1, 0, 1)),
        Vector((2, 0, 1)),
    ]
    initial = Vector((1.0, 0.0, 0.0))
    frames = field.parallel_transport_frames(axis, initial)
    _frames_orthonormal(frames)

    # The first frame's tangent points +Z; the last points +X.
    assert _almost(frames[0][1].z, 1.0, 1e-5)
    assert _almost(frames[-1][1].x, 1.0, 1e-5)


def test_transport_frames_helix_no_flip():
    n = 32
    radius = 1.0
    pitch = 0.25
    axis = [
        Vector(
            (
                radius * math.cos(2 * math.pi * i / n),
                radius * math.sin(2 * math.pi * i / n),
                pitch * i / n,
            )
        )
        for i in range(n + 1)
    ]
    initial = Vector((0.0, 0.0, 1.0))
    frames = field.parallel_transport_frames(axis, initial)
    _frames_orthonormal(frames)

    # No flip — consecutive normals should not reverse direction.
    for i in range(1, len(frames)):
        dot = frames[i - 1][2].dot(frames[i][2])
        assert dot > 0.0, f"normal flipped at index {i}: dot={dot}"


# ---------------------------------------------------------------------------
# is_hard_surface
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cv,tv,expected",
    [
        (0.01, 0.01, True),     # both low → hard
        (0.10, 0.01, False),    # curvature too high
        (0.01, 0.10, False),    # thickness too varied
        (0.99, 0.99, False),    # both high
    ],
)
def test_is_hard_surface(cv, tv, expected):
    assert field.is_hard_surface(cv, tv) is expected


# ---------------------------------------------------------------------------
# local_cross_field — orientation interpolation
# ---------------------------------------------------------------------------


class _FakeSample:
    def __init__(self, position):
        self.position = position
        self.normal = Vector((0.0, 0.0, 1.0))


def test_local_cross_field_no_constraints_returns_default():
    samples = [_FakeSample(Vector((0, 0, 0)))]
    result = field.local_cross_field(samples, [])
    assert result == Vector((0.0, 0.0, 1.0))


def test_local_cross_field_returns_dominant_direction():
    samples = [_FakeSample(Vector((0, 0, 0))), _FakeSample(Vector((1, 0, 0)))]
    constraints = [
        (Vector((-1, 0, 0)), Vector((1.0, 0.0, 0.0))),
        (Vector((2, 0, 0)), Vector((1.0, 0.0, 0.0))),
    ]
    result = field.local_cross_field(samples, constraints)
    assert _almost(result.x, 1.0, 1e-3)
    assert _almost(result.y, 0.0, 1e-3)
    assert _almost(result.z, 0.0, 1e-3)


# ---------------------------------------------------------------------------
# principal_curvature_direction
# ---------------------------------------------------------------------------


def test_principal_curvature_direction_too_few_samples_falls_back():
    samples = [_FakeSample(Vector((0, 0, 0)))]
    result = field.principal_curvature_direction(samples)
    assert result == Vector((0.0, 1.0, 0.0))


def test_principal_curvature_direction_smoke():
    # Build samples whose normals vary almost exclusively along +X.
    samples = []
    for i in range(20):
        s = _FakeSample(Vector((0, 0, 0)))
        s.normal = Vector(((i - 10) * 0.05, 1.0, 0.0))
        s.normal.normalize()
        samples.append(s)
    # We don't pin a specific direction; we only check it's a unit vector.
    result = field.principal_curvature_direction(samples)
    assert _almost(result.length, 1.0, 1e-5)
