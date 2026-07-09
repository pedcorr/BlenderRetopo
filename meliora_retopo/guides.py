"""Flow guide strokes — user-sketched curves that steer the quad flow.

A guide stroke is a polyline of world-space points lying on the sculpt
surface, drawn by the artist with :class:`MELIORA_OT_draw_guide`.  Each
stroke constrains the 4-RoSy orientation field the same way sharp edges
do (see ``field_remesh._apply_sharp_edge_theta``): every mesh vertex
within the influence radius of a stroke gets its field angle pinned to
the local stroke tangent, and the Jacobi smoother propagates that
alignment outward.  The result is edge loops that follow the sketch —
the RetopoSketch / ZRemesher-guide-curve workflow.

This module is intentionally free of ``bpy`` imports so the constraint
math is unit-testable outside Blender.  Everything Blender-specific
(the modal draw operator, viewport overlay, scene persistence) lives in
``ui/operators.py`` and ``ui/overlays.py``.
"""

from __future__ import annotations

import json
import math

import numpy as np

from . import constants
from .logging_setup import get_logger

_log = get_logger("guides")


# ---------------------------------------------------------------------------
# Stroke resampling
# ---------------------------------------------------------------------------


def resample_stroke(points, spacing: float):
    """Resample a polyline to (approximately) uniform ``spacing``.

    Mouse-sampled strokes have wildly uneven point density (slow strokes
    oversample, fast flicks undersample).  Uniform resampling bounds the
    segment count for the constraint pass and gives each segment a
    meaningful tangent.  First and last points are always preserved.
    """
    P = np.asarray(points, dtype=np.float64)
    if len(P) < 2 or spacing <= 0.0:
        return P

    seg = np.diff(P, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    total = float(seg_len.sum())
    if total < spacing:
        return np.array([P[0], P[-1]])

    # Arc-length position of every input point.
    arc = np.concatenate([[0.0], np.cumsum(seg_len)])
    n_out = max(2, int(round(total / spacing)) + 1)
    targets = np.linspace(0.0, total, n_out)

    # For each target arc length, find its containing segment and lerp.
    idx = np.clip(np.searchsorted(arc, targets, side="right") - 1, 0, len(seg) - 1)
    local = (targets - arc[idx]) / np.maximum(seg_len[idx], 1e-12)
    return P[idx] + local[:, None] * seg[idx]


# ---------------------------------------------------------------------------
# Orientation-field constraints from strokes
# ---------------------------------------------------------------------------


def stroke_theta_constraints(V, Nv, Tv, Bv, strokes, radius: float,
                             theta=None, fixed=None):
    """Pin the orientation field to stroke tangents near each stroke.

    For every vertex within ``radius`` of a stroke polyline, the tangent
    of the nearest stroke segment is projected into the vertex tangent
    plane and converted to a field angle.  When several strokes overlap,
    the closest one wins.  Vertices where the stroke runs perpendicular
    to the surface (degenerate projection) are left unconstrained.

    Parameters
    ----------
    V, Nv, Tv, Bv : ``(n, 3)`` float arrays — positions, normals and
        tangent frames, in the same space as the stroke points.
    strokes : iterable of ``(k, 3)`` point sequences.
    radius : influence radius in world units.
    theta, fixed : optional existing constraint state to build on
        (e.g. sharp-edge output).  Stroke constraints override previous
        values — an explicit sketch is stronger user intent than an
        auto-detected feature.

    Returns ``(theta_out, fixed_mask)``.
    """
    n = len(V)
    theta_out = np.array(theta, dtype=np.float64, copy=True) if theta is not None else np.zeros(n)
    fixed_out = np.array(fixed, dtype=bool, copy=True) if fixed is not None else np.zeros(n, bool)
    strokes = list(strokes or ())
    if radius <= 0.0:
        return theta_out, fixed_out

    best_d2 = np.full(n, np.inf)
    r2 = radius * radius
    n_constrained_before = int(fixed_out.sum())

    for stroke in strokes:
        P = resample_stroke(stroke, spacing=radius * constants.GUIDE_RESAMPLE_FACTOR)
        if len(P) < 2:
            continue
        P0 = P[:-1]
        seg = np.diff(P, axis=0)
        seg_len2 = np.einsum("ij,ij->i", seg, seg)
        ok_seg = seg_len2 > 1e-16
        P0, seg, seg_len2 = P0[ok_seg], seg[ok_seg], seg_len2[ok_seg]
        if len(P0) == 0:
            continue

        # AABB prefilter — only vertices near the stroke's bounding box.
        lo = P.min(axis=0) - radius
        hi = P.max(axis=0) + radius
        cand = np.where(((V >= lo) & (V <= hi)).all(axis=1))[0]

        # Chunked point-to-segment distance to bound peak memory at
        # chunk × n_segments.
        for s in range(0, len(cand), 2048):
            idx = cand[s:s + 2048]
            Q = V[idx]                                          # (m, 3)
            d = Q[:, None, :] - P0[None, :, :]                  # (m, k, 3)
            t = np.clip(np.einsum("mkj,kj->mk", d, seg) / seg_len2[None, :], 0.0, 1.0)
            closest = P0[None, :, :] + t[..., None] * seg[None, :, :]
            d2 = ((Q[:, None, :] - closest) ** 2).sum(axis=2)   # (m, k)
            kbest = d2.argmin(axis=1)
            dbest = d2[np.arange(len(idx)), kbest]

            better = (dbest <= r2) & (dbest < best_d2[idx])
            if not better.any():
                continue

            vi = idx[better]
            dirs = seg[kbest[better]]
            dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)

            # Project the stroke tangent into each vertex tangent plane.
            dt = dirs - np.einsum("ij,ij->i", dirs, Nv[vi])[:, None] * Nv[vi]
            dl = np.linalg.norm(dt, axis=1)
            planar = dl > 1e-6
            vi = vi[planar]
            if len(vi) == 0:
                continue
            dt = dt[planar] / dl[planar][:, None]

            theta_out[vi] = np.arctan2(
                np.einsum("ij,ij->i", dt, Bv[vi]),
                np.einsum("ij,ij->i", dt, Tv[vi]),
            )
            fixed_out[vi] = True
            best_d2[vi] = dbest[better][planar]

    n_new = int(fixed_out.sum()) - n_constrained_before
    _log.info("guide constraints: %d vertices pinned (radius=%.4f, %d strokes)",
              max(n_new, 0), radius, len(strokes))
    return theta_out, fixed_out


def auto_guide_radius(total_area: float, target_faces: int) -> float:
    """Default influence radius: a factor of the expected quad edge length."""
    quad_size = math.sqrt(max(total_area, 1e-12) / max(target_faces, 1))
    return quad_size * constants.GUIDE_RADIUS_QUAD_FACTOR


# ---------------------------------------------------------------------------
# Exact loop snapping — turn each stroke into a literal edge path
# ---------------------------------------------------------------------------


def _vertex_adjacency(n: int, E):
    adj: list = [[] for _ in range(n)]
    for a, b in np.asarray(E, dtype=np.int64):
        adj[a].append(int(b))
        adj[b].append(int(a))
    return adj


def snap_loops_to_strokes(V, E, strokes, radius: float):
    """Snap the quad-mesh edge chain nearest each stroke onto the stroke.

    The field constraints make edge loops *follow* a stroke approximately;
    this pass makes one loop match it exactly.  Per stroke:

    1. Compute, for every vertex within ``radius`` of the (resampled)
       stroke, its distance ``d``, arc-length parameter ``t`` and closest
       point on the polyline.
    2. Greedy monotonic walk: start at the in-band vertex with the
       smallest ``t`` and repeatedly step to the adjacent in-band vertex
       with the smallest ``d`` among those strictly further along the
       stroke.  When the walk dead-ends (field singularity, mesh
       boundary), it restarts at the next unvisited in-band vertex
       further along, so interruptions cost a gap, not the whole stroke.
    3. Snap every chain vertex to its closest point on the polyline.

    Walking a single monotone chain (instead of snapping the whole band)
    is what prevents two parallel loops from collapsing onto the same
    curve.  ``radius`` should therefore stay below the mean quad edge
    length — ``constants.GUIDE_SNAP_EDGE_FACTOR`` × mean edge is the
    intended value.

    Parameters
    ----------
    V : ``(n, 3)`` float array of vertex positions (same space as strokes).
    E : ``(m, 2)`` int array of unique mesh edges.
    strokes : iterable of ``(k, 3)`` point sequences.
    radius : snap band radius in world units.

    Returns ``(V_out, snapped_indices)``.
    """
    V_out = np.array(V, dtype=np.float64, copy=True)
    strokes = list(strokes or ())
    n = len(V_out)
    if radius <= 0.0 or not strokes or n == 0 or len(E) == 0:
        return V_out, np.zeros(0, dtype=np.int64)

    adj = _vertex_adjacency(n, E)
    snapped_all: set = set()

    for stroke in strokes:
        P = resample_stroke(stroke, spacing=radius * constants.GUIDE_RESAMPLE_FACTOR)
        if len(P) < 2:
            continue
        seg = np.diff(P, axis=0)
        seg_len2 = np.einsum("ij,ij->i", seg, seg)
        ok_seg = seg_len2 > 1e-16
        P0, seg, seg_len2 = P[:-1][ok_seg], seg[ok_seg], seg_len2[ok_seg]
        if len(P0) == 0:
            continue
        seg_len = np.sqrt(seg_len2)
        arc0 = np.concatenate([[0.0], np.cumsum(seg_len)])[:-1]

        lo = P.min(axis=0) - radius
        hi = P.max(axis=0) + radius
        cand = np.where(((V_out >= lo) & (V_out <= hi)).all(axis=1))[0]
        if len(cand) == 0:
            continue

        d_best = np.full(n, np.inf)
        t_best = np.zeros(n)
        c_best = np.zeros((n, 3))
        for s in range(0, len(cand), 2048):
            idx = cand[s:s + 2048]
            Q = V_out[idx]
            dvec = Q[:, None, :] - P0[None, :, :]
            tt = np.clip(np.einsum("mkj,kj->mk", dvec, seg) / seg_len2[None, :], 0.0, 1.0)
            closest = P0[None, :, :] + tt[..., None] * seg[None, :, :]
            d2 = ((Q[:, None, :] - closest) ** 2).sum(axis=2)
            kb = d2.argmin(axis=1)
            rows = np.arange(len(idx))
            d_best[idx] = np.sqrt(d2[rows, kb])
            t_best[idx] = arc0[kb] + tt[rows, kb] * seg_len[kb]
            c_best[idx] = closest[rows, kb]

        band = [int(v) for v in np.where(d_best <= radius)[0]]
        if not band:
            continue
        band_set = set(band)
        by_t = sorted(band, key=lambda v: (t_best[v], d_best[v]))

        visited: set = set()
        chain: list = []
        current: int | None = by_t[0]
        while current is not None:
            visited.add(current)
            chain.append(current)
            nbrs = [w for w in adj[current]
                    if w in band_set and w not in visited
                    and t_best[w] > t_best[current] + 1e-12]
            if nbrs:
                current = min(nbrs, key=lambda w: d_best[w])
            else:
                t_now = t_best[current]
                current = next(
                    (v for v in by_t
                     if v not in visited and t_best[v] > t_now + 1e-12),
                    None,
                )

        for v in chain:
            V_out[v] = c_best[v]
        snapped_all.update(chain)

    snapped_idx = np.array(sorted(snapped_all), dtype=np.int64)
    _log.info("loop snap: %d vertices snapped onto %d stroke(s) (radius=%.4f)",
              len(snapped_idx), len(strokes), radius)
    return V_out, snapped_idx


def relax_around(V, E, snapped_idx, iterations: int | None = None,
                 factor: float | None = None):
    """Laplacian-relax the 1-ring neighbourhood of snapped vertices.

    Snapping pulls one chain of vertices sideways; the untouched
    neighbours can be left with pinched or flipped quads.  A light relax
    of only the immediate neighbours (never the snapped vertices
    themselves, so the exact path is preserved) redistributes the
    distortion.  Returns a new vertex array.
    """
    if iterations is None:
        iterations = constants.GUIDE_SNAP_RELAX_ITERATIONS
    if factor is None:
        factor = constants.GUIDE_SNAP_RELAX_FACTOR

    V_out = np.array(V, dtype=np.float64, copy=True)
    if len(snapped_idx) == 0 or len(E) == 0 or iterations <= 0:
        return V_out

    adj = _vertex_adjacency(len(V_out), E)
    snapped = {int(v) for v in snapped_idx}
    ring = sorted({w for v in snapped for w in adj[v]} - snapped)

    for _ in range(iterations):
        updates = {}
        for v in ring:
            if not adj[v]:
                continue
            centroid = V_out[adj[v]].mean(axis=0)
            updates[v] = V_out[v] + factor * (centroid - V_out[v])
        for v, p in updates.items():
            V_out[v] = p
    return V_out


# ---------------------------------------------------------------------------
# Serialization — strokes persist in the .blend via a scene StringProperty
# ---------------------------------------------------------------------------


def strokes_to_json(strokes) -> str:
    """Serialize strokes to a compact JSON string, capped for safety."""
    out = []
    for stroke in list(strokes)[: constants.MAX_GUIDE_STROKES]:
        pts = [[round(float(c), 5) for c in p]
               for p in list(stroke)[: constants.MAX_GUIDE_POINTS_PER_STROKE]]
        if len(pts) >= 2:
            out.append(pts)
    return json.dumps(out, separators=(",", ":"))


def strokes_from_json(text: str):
    """Parse strokes from JSON, validating structure and clamping sizes.

    Returns a list of ``(k, 3)`` float lists.  Malformed input yields an
    empty list rather than raising — the scene property is user-visible
    data and must never break addon registration or a draw callback.
    """
    try:
        data = json.loads(text or "[]")
    except (ValueError, TypeError):
        _log.warning("guide stroke JSON malformed — discarding")
        return []
    if not isinstance(data, list):
        return []

    strokes = []
    for raw in data[: constants.MAX_GUIDE_STROKES]:
        if not isinstance(raw, list):
            continue
        pts = []
        for p in raw[: constants.MAX_GUIDE_POINTS_PER_STROKE]:
            if (isinstance(p, (list, tuple)) and len(p) == 3
                    and all(isinstance(c, (int, float)) and math.isfinite(c) for c in p)):
                pts.append([float(c) for c in p])
        if len(pts) >= 2:
            strokes.append(pts)
    return strokes
