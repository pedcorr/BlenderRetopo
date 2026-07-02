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


def _grid_quad_edges(n: int):
    """Unique edges of the n×n grid produced by ``_flat_grid`` (row-major)."""
    edges = []
    for j in range(n):
        for i in range(n - 1):
            edges.append((j * n + i, j * n + i + 1))
    for j in range(n - 1):
        for i in range(n):
            edges.append((j * n + i, (j + 1) * n + i))
    return np.array(edges, dtype=np.int64)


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
# snap_loops_to_strokes — exact edge-path snapping
# ---------------------------------------------------------------------------


class TestSnapLoopsToStrokes:
    # Grid spacing is 0.2 (11 verts across [-1, 1]).

    def test_row_snaps_exactly_onto_offset_stroke(self):
        V, _, _, _ = _flat_grid(n=11)
        E = _grid_quad_edges(11)
        stroke = [[-1.0, 0.03, 0.0], [1.0, 0.03, 0.0]]
        V_out, snapped = guides.snap_loops_to_strokes(V, E, [stroke], radius=0.1)

        # The full y=0 row (11 verts) is the nearest chain and snaps onto y=0.03.
        row = np.where(np.abs(V[:, 1]) < 1e-9)[0]
        assert set(snapped) == set(row)
        assert np.allclose(V_out[row, 1], 0.03)
        assert np.allclose(V_out[row, 0], V[row, 0])  # x preserved along the line
        # Everything else untouched.
        others = np.setdiff1d(np.arange(len(V)), row)
        assert np.allclose(V_out[others], V[others])

    def test_single_monotone_chain_no_parallel_loop_collapse(self):
        V, _, _, _ = _flat_grid(n=11)
        E = _grid_quad_edges(11)
        # Stroke exactly between two rows: with a band radius that includes
        # both, only ONE chain may snap — otherwise the rows collapse together.
        stroke = [[-1.0, 0.1, 0.0], [1.0, 0.1, 0.0]]
        V_out, snapped = guides.snap_loops_to_strokes(V, E, [stroke], radius=0.15)
        assert len(snapped) > 0
        snapped_rows = {round(float(V[v, 1]), 6) for v in snapped}
        assert len(snapped_rows) == 1
        assert np.allclose(V_out[snapped, 1], 0.1)

    def test_diagonal_stroke_staircase_lands_on_line(self):
        V, _, _, _ = _flat_grid(n=11)
        E = _grid_quad_edges(11)
        stroke = [[-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]]
        V_out, snapped = guides.snap_loops_to_strokes(V, E, [stroke], radius=0.2)
        assert len(snapped) >= 11
        # Every snapped vertex lies exactly on the diagonal after snapping.
        d = np.abs(V_out[snapped, 0] - V_out[snapped, 1]) / math.sqrt(2)
        assert float(d.max()) < 1e-9
        assert np.allclose(V_out[snapped, 2], 0.0)

    def test_walk_restarts_past_gaps(self):
        # Band radius so tight that only exact-diagonal vertices qualify.
        # They are not graph-adjacent (no diagonal edges in a grid), so the
        # walk must restart at every vertex — all of them still get snapped.
        V, _, _, _ = _flat_grid(n=11)
        E = _grid_quad_edges(11)
        stroke = [[-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]]
        V_out, snapped = guides.snap_loops_to_strokes(V, E, [stroke], radius=0.05)
        diagonal = np.where(np.abs(V[:, 0] - V[:, 1]) < 1e-9)[0]
        assert set(snapped) == set(diagonal)
        assert np.allclose(V_out, V)  # already on the stroke — no movement

    def test_far_stroke_is_a_noop(self):
        V, _, _, _ = _flat_grid(n=5)
        E = _grid_quad_edges(5)
        stroke = [[10.0, 10.0, 0.0], [12.0, 10.0, 0.0]]
        V_out, snapped = guides.snap_loops_to_strokes(V, E, [stroke], radius=0.1)
        assert len(snapped) == 0
        assert np.allclose(V_out, V)

    def test_degenerate_inputs(self):
        V, _, _, _ = _flat_grid(n=5)
        E = _grid_quad_edges(5)
        stroke = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        _v, snapped = guides.snap_loops_to_strokes(V, E, [stroke], radius=0.0)
        assert len(snapped) == 0
        _v, snapped = guides.snap_loops_to_strokes(V, E, [], radius=0.1)
        assert len(snapped) == 0
        _v, snapped = guides.snap_loops_to_strokes(V, np.zeros((0, 2), int), [stroke], radius=0.1)
        assert len(snapped) == 0


# ---------------------------------------------------------------------------
# relax_around
# ---------------------------------------------------------------------------


class TestRelaxAround:
    def test_snapped_fixed_ring_moves(self):
        V, _, _, _ = _flat_grid(n=11)
        E = _grid_quad_edges(11)
        stroke = [[-1.0, 0.07, 0.0], [1.0, 0.07, 0.0]]
        V_snap, snapped = guides.snap_loops_to_strokes(V, E, [stroke], radius=0.1)
        assert len(snapped) > 0

        V_relaxed = guides.relax_around(V_snap, E, snapped)
        # Snapped chain stays exactly on the stroke.
        assert np.allclose(V_relaxed[snapped], V_snap[snapped])
        # 1-ring neighbours moved toward the displaced chain.
        ring_row = np.where(np.abs(V[:, 1] - 0.2) < 1e-9)[0]
        interior = [v for v in ring_row if 0.3 > abs(V[v, 0])]
        assert not np.allclose(V_relaxed[interior], V_snap[interior])
        # Vertices far from the chain are untouched.
        far = np.where(np.abs(V[:, 1]) > 0.45)[0]
        assert np.allclose(V_relaxed[far], V_snap[far])

    def test_empty_snap_is_noop(self):
        V, _, _, _ = _flat_grid(n=5)
        E = _grid_quad_edges(5)
        out = guides.relax_around(V, E, np.zeros(0, dtype=np.int64))
        assert np.allclose(out, V)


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
