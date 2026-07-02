"""Tests for the flow-guide stroke math (``meliora_retopo.guides``).

Pure numpy — no Blender required.  Geometry setup mirrors what the
field remesher hands the constraint pass: a flat grid in the XY plane
with +Z normals, so tangent frames are the world axes and expected
theta values are trivial to compute by hand.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from meliora_retopo import constants, guides


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _flat_grid(n: int = 11, extent: float = 1.0):
    """An n×n vertex grid in the z=0 plane with axis-aligned frames."""
    xs = np.linspace(-extent, extent, n)
    X, Y = np.meshgrid(xs, xs)
    V = np.stack([X.ravel(), Y.ravel(), np.zeros(n * n)], axis=1)
    Nv = np.tile([0.0, 0.0, 1.0], (n * n, 1))
    Tv = np.tile([1.0, 0.0, 0.0], (n * n, 1))
    Bv = np.tile([0.0, 1.0, 0.0], (n * n, 1))
    return V, Nv, Tv, Bv


def _angles_equal_mod_quarter_pi(a: float, b: float) -> bool:
    """4-RoSy equivalence: angles matching modulo 90 degrees."""
    d = (a - b) % (math.pi / 2)
    return min(d, math.pi / 2 - d) < 1e-6


# ---------------------------------------------------------------------------
# resample_stroke
# ---------------------------------------------------------------------------


class TestResampleStroke:
    def test_uniform_spacing_on_straight_line(self):
        pts = [[0, 0, 0], [10, 0, 0]]
        out = guides.resample_stroke(pts, spacing=1.0)
        assert len(out) == 11
        gaps = np.linalg.norm(np.diff(out, axis=0), axis=1)
        assert np.allclose(gaps, 1.0)

    def test_endpoints_preserved(self):
        pts = [[0, 0, 0], [3, 4, 0], [3, 4, 5]]
        out = guides.resample_stroke(pts, spacing=0.7)
        assert np.allclose(out[0], pts[0])
        assert np.allclose(out[-1], pts[-1])

    def test_short_stroke_collapses_to_endpoints(self):
        pts = [[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]]
        out = guides.resample_stroke(pts, spacing=5.0)
        assert len(out) == 2
        assert np.allclose(out[0], [0, 0, 0])
        assert np.allclose(out[-1], [0.2, 0, 0])

    def test_degenerate_inputs_pass_through(self):
        assert len(guides.resample_stroke([[1, 2, 3]], 1.0)) == 1
        assert len(guides.resample_stroke([], 1.0)) == 0
        out = guides.resample_stroke([[0, 0, 0], [1, 0, 0]], spacing=0.0)
        assert len(out) == 2


# ---------------------------------------------------------------------------
# stroke_theta_constraints
# ---------------------------------------------------------------------------


class TestStrokeThetaConstraints:
    def test_diagonal_stroke_pins_diagonal_theta(self):
        V, Nv, Tv, Bv = _flat_grid()
        stroke = [[-1, -1, 0], [1, 1, 0]]  # 45° in the tangent plane
        theta, fixed = guides.stroke_theta_constraints(
            V, Nv, Tv, Bv, [stroke], radius=0.15
        )
        assert fixed.any()
        for vi in np.where(fixed)[0]:
            assert _angles_equal_mod_quarter_pi(theta[vi], math.pi / 4)

    def test_only_vertices_within_radius_constrained(self):
        V, Nv, Tv, Bv = _flat_grid()
        stroke = [[-1, 0, 0], [1, 0, 0]]  # along the x-axis
        radius = 0.15
        _theta, fixed = guides.stroke_theta_constraints(
            V, Nv, Tv, Bv, [stroke], radius=radius
        )
        dist_to_axis = np.abs(V[:, 1])
        assert fixed[dist_to_axis <= radius].all()
        assert not fixed[dist_to_axis > radius].any()

    def test_perpendicular_stroke_is_skipped(self):
        # A stroke plunging straight along the normal has no tangent-plane
        # component — those vertices must stay unconstrained.
        V, Nv, Tv, Bv = _flat_grid()
        stroke = [[0, 0, -1], [0, 0, 1]]
        _theta, fixed = guides.stroke_theta_constraints(
            V, Nv, Tv, Bv, [stroke], radius=0.2
        )
        assert not fixed.any()

    def test_nearest_stroke_wins_on_overlap(self):
        V, Nv, Tv, Bv = _flat_grid(n=21)
        # x-aligned stroke exactly on the axis; y-aligned stroke offset so
        # on-axis vertices are closer to the first.
        x_stroke = [[-1, 0, 0], [1, 0, 0]]
        y_stroke = [[0.05, -1, 0], [0.05, 1, 0]]
        theta, fixed = guides.stroke_theta_constraints(
            V, Nv, Tv, Bv, [y_stroke, x_stroke], radius=0.12
        )
        on_axis = np.where((np.abs(V[:, 1]) < 1e-9) & (np.abs(V[:, 0]) > 0.3))[0]
        assert len(on_axis) > 0
        for vi in on_axis:
            assert fixed[vi]
            assert _angles_equal_mod_quarter_pi(theta[vi], 0.0)

    def test_builds_on_existing_constraints_and_overrides(self):
        V, Nv, Tv, Bv = _flat_grid()
        n = len(V)
        prior_theta = np.full(n, 0.3)
        prior_fixed = np.zeros(n, bool)
        prior_fixed[0] = True  # e.g. a sharp-edge constraint far from the stroke

        stroke = [[-1, 1, 0], [1, 1, 0]]  # top row of the grid
        theta, fixed = guides.stroke_theta_constraints(
            V, Nv, Tv, Bv, [stroke], radius=0.15,
            theta=prior_theta, fixed=prior_fixed,
        )
        # Prior constraint survives; untouched values keep prior theta.
        assert fixed[0]
        assert theta[0] == pytest.approx(0.3)
        # Stroke vertices got overridden to the stroke direction (0 mod π/2).
        stroke_verts = np.where(np.abs(V[:, 1] - 1.0) < 1e-9)[0]
        assert fixed[stroke_verts].all()
        for vi in stroke_verts:
            assert _angles_equal_mod_quarter_pi(theta[vi], 0.0)

    def test_zero_radius_is_a_noop(self):
        V, Nv, Tv, Bv = _flat_grid()
        _theta, fixed = guides.stroke_theta_constraints(
            V, Nv, Tv, Bv, [[[-1, 0, 0], [1, 0, 0]]], radius=0.0
        )
        assert not fixed.any()

    def test_no_strokes_is_a_noop(self):
        V, Nv, Tv, Bv = _flat_grid()
        theta, fixed = guides.stroke_theta_constraints(V, Nv, Tv, Bv, [], radius=0.2)
        assert not fixed.any()
        assert np.allclose(theta, 0.0)


# ---------------------------------------------------------------------------
# auto_guide_radius
# ---------------------------------------------------------------------------


class TestAutoGuideRadius:
    def test_scales_with_quad_size(self):
        # 100 area units / 100 quads → quad edge 1.0 → radius = factor.
        r = guides.auto_guide_radius(total_area=100.0, target_faces=100)
        assert r == pytest.approx(constants.GUIDE_RADIUS_QUAD_FACTOR)

    def test_guards_degenerate_inputs(self):
        assert guides.auto_guide_radius(0.0, 0) > 0.0


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_roundtrip(self):
        strokes = [
            [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
            [[-1.5, 0.25, 9.0], [2.0, 2.0, 2.0]],
        ]
        out = guides.strokes_from_json(guides.strokes_to_json(strokes))
        assert len(out) == 2
        for a, b in zip(out, strokes):
            assert np.allclose(a, b, atol=1e-4)

    def test_malformed_json_returns_empty(self):
        assert guides.strokes_from_json("{not json") == []
        assert guides.strokes_from_json("") == []
        assert guides.strokes_from_json(None) == []
        assert guides.strokes_from_json('{"a": 1}') == []

    def test_invalid_points_dropped(self):
        text = json.dumps([
            [[0, 0, 0], [1, 1]],                    # bad point → stroke has 1 pt → dropped
            [[0, 0, 0], "junk", [1, 1, 1]],         # junk skipped, 2 valid pts kept
            "not a stroke",
            [[0, 0, float("nan")], [1, 1, 1]],       # NaN not representable in strict JSON anyway
        ])
        # json.dumps writes NaN as 'NaN' which json.loads accepts — the
        # validator must still reject the non-finite coordinate.
        out = guides.strokes_from_json(text)
        assert out == [[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]

    def test_stroke_count_capped(self):
        many = [[[0, 0, 0], [1, 0, 0]]] * (constants.MAX_GUIDE_STROKES + 50)
        out = guides.strokes_from_json(json.dumps(many))
        assert len(out) == constants.MAX_GUIDE_STROKES

    def test_short_strokes_not_serialized(self):
        text = guides.strokes_to_json([[[1, 2, 3]]])
        assert guides.strokes_from_json(text) == []
