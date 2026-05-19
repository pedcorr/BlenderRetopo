"""Step 15 — Edge loop selection for semantic zone injection.

Given a SemanticZone (world space) and a bmesh, finds the connected
set of edges that best represents the zone's cross-section plane.

The caller passes ``mw_inv`` (the object's matrix_world.inverted()) so
the world-space zone coordinates can be transformed into bmesh local
space before any geometric comparison.

Return value: list of BMEdge, or None if no valid ring found.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .logging_setup import get_logger
from .semantic_detector import SemanticZone

_log = get_logger("loop_finder")


def find_loop_at_zone(bm, zone: SemanticZone, mw_inv) -> Optional[list]:
    """Return a connected ring of BMEdge objects crossing zone's plane.

    Edges are candidates when their two endpoints lie on opposite sides of
    the plane AND their crossing point is within zone.radius of zone.center
    (both measured in local space after transforming through mw_inv).

    The largest connected component of candidate edges is returned.  On a
    uniform QuadriFlow mesh this is almost always a single clean ring.
    """
    from mathutils import Vector  # type: ignore

    # World-space → local-space transform for position and normal
    center_ls = mw_inv @ Vector(zone.center.tolist())
    # Normals transform by the inverse-transpose of the 3×3 part
    normal_ls = mw_inv.to_3x3().transposed() @ Vector(zone.normal.tolist())
    normal_ls.normalize()

    c = np.array(center_ls[:])
    n = np.array(normal_ls[:])

    # Local-space influence radius: scale world radius by mean object scale
    obj_scale = mw_inv.inverted().to_scale()
    mean_scale = (abs(obj_scale.x) + abs(obj_scale.y) + abs(obj_scale.z)) / 3.0
    radius_ls = zone.radius / max(mean_scale, 1e-6)

    # --- Candidate edges: straddle the plane and cross within radius --------
    candidates = []
    for edge in bm.edges:
        v0 = np.array(edge.verts[0].co[:])
        v1 = np.array(edge.verts[1].co[:])
        d0 = float(np.dot(v0 - c, n))
        d1 = float(np.dot(v1 - c, n))
        if d0 * d1 >= 0:
            continue  # same side of plane
        denom = d0 - d1
        t = d0 / denom if abs(denom) > 1e-12 else 0.5
        crossing = v0 + t * (v1 - v0)
        if np.linalg.norm(crossing - c) > radius_ls:
            continue
        candidates.append(edge)

    if not candidates:
        _log.debug("No candidate edges for zone '%s' (radius_ls=%.3f).",
                   zone.label, radius_ls)
        return None

    # --- Connected components via BFS on candidate adjacency ----------------
    vert_to_cand: dict[int, list] = {}
    for edge in candidates:
        for vert in edge.verts:
            vert_to_cand.setdefault(vert.index, []).append(edge)

    visited_e: set[int] = set()
    rings: list[list] = []

    for start in candidates:
        if start.index in visited_e:
            continue
        ring = [start]
        visited_e.add(start.index)
        queue = [start]
        while queue:
            e = queue.pop()
            for vert in e.verts:
                for nb in vert_to_cand.get(vert.index, []):
                    if nb.index not in visited_e:
                        visited_e.add(nb.index)
                        ring.append(nb)
                        queue.append(nb)
        rings.append(ring)

    best = max(rings, key=len)
    _log.info(
        "Loop for zone '%s': %d edges  (%d components).",
        zone.label, len(best), len(rings),
    )
    return best
