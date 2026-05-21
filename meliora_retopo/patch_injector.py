"""Step 16 — Topology patch injection at semantic zone boundaries.

Three injection strategies, one per zone_type:

  joint      → edges that straddle the joint plane within ``zone.radius`` are
               marked with ``crease_edge=1``.  No new vertices or faces are
               added, so the mesh stays 100% quads.  The crease ring is
               visible in the viewport and respected by Catmull-Clark subdiv.

  eye_socket → faces within zone.radius are deleted, leaving a clean hole.
               Boundary verts of the hole are collected before deletion so
               they can be used as anchor points for the patch inlet ring.
               If the library contains a "patches/eyes" entry it is appended,
               the inlet ring is aligned and welded to the hole boundary, and
               merge_by_distance in a subsequent finalize pass closes the seam.
               Without a library entry the hole is left open.

  limb_cap   → open boundary edges near the zone are located.  If a
               "patches/caps" entry exists in the library it is appended
               and positioned at the open boundary centroid.  The seam is
               closed by the existing finalize path.
"""

from __future__ import annotations

from typing import Optional

from .logging_setup import get_logger
from .semantic_detector import SemanticZone

_log = get_logger("patch_injector")


def inject_at_zone(
    retopo_obj,
    zone: SemanticZone,
    loop_edges: Optional[list],
    library: dict,
    sandbox_root: str,
    sculpt_obj,
    inject_concavities: bool = False,
) -> bool:
    """Inject a topology patch at ``zone`` in ``retopo_obj``.

    ``inject_concavities`` must be True to run eye_socket/mouth hole injection.
    It defaults to False because concavity detection has no anatomical context —
    on non-humanoid meshes it finds body hollows, not facial features.  Pass
    True only when the user has vertex-group hints confirming the region.

    Returns True when the mesh was modified.
    """
    if zone.zone_type == "joint":
        return _inject_joint_bisect(retopo_obj, zone)
    if zone.zone_type == "limb_cap":
        return _inject_limb_cap(retopo_obj, zone, library, sandbox_root, sculpt_obj)
    if zone.zone_type in ("eye_socket", "mouth"):
        if not inject_concavities:
            _log.debug(
                "Skipping concavity injection for '%s' (inject_concavities=False).",
                zone.label,
            )
            return False
        patch_cat = "patches/mouth" if zone.zone_type == "mouth" else "patches/eyes"
        return _inject_eye_hole(retopo_obj, zone, library, sandbox_root, sculpt_obj, patch_cat)
    _log.debug("No injection handler for zone_type '%s'.", zone.zone_type)
    return False


# ---------------------------------------------------------------------------
# Joint ring — crease marking
# ---------------------------------------------------------------------------

def _inject_joint_bisect(retopo_obj, zone: SemanticZone) -> bool:
    """Mark the existing edge loop nearest the joint plane as a seam/crease.

    Rather than bisecting the mesh (which creates tris and n-gons wherever the
    cutting plane crosses a quad at an angle), we find the edges that already
    straddle the zone plane and flag them with a crease value of 1.  This
    preserves 100% quad topology while still giving the deformation rig a
    topologically meaningful crease ring at every joint.

    The crease is visible in the viewport as a pink ring and is respected by
    the Catmull-Clark subdiv modifier — the standard way to harden a joint
    boundary in Blender without adding extra edge loops.
    """
    import bmesh  # type: ignore
    from mathutils import Vector  # type: ignore

    bm = bmesh.new()
    bm.from_mesh(retopo_obj.data)
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    mw_inv = retopo_obj.matrix_world.inverted()
    center_ls = mw_inv @ Vector(zone.center.tolist())
    normal_ls = mw_inv.to_3x3().transposed() @ Vector(zone.normal.tolist())
    normal_ls.normalize()

    obj_scale = retopo_obj.matrix_world.to_scale()
    mean_scale = (abs(obj_scale.x) + abs(obj_scale.y) + abs(obj_scale.z)) / 3.0
    radius_ls = zone.radius / max(mean_scale, 1e-6)

    import numpy as np
    c = np.array(center_ls[:])
    n = np.array(normal_ls[:])

    crease_layer = bm.edges.layers.float.get("crease_edge") or \
                   bm.edges.layers.float.new("crease_edge")

    n_marked = 0
    for edge in bm.edges:
        v0 = np.array(edge.verts[0].co[:])
        v1 = np.array(edge.verts[1].co[:])
        d0 = float(np.dot(v0 - c, n))
        d1 = float(np.dot(v1 - c, n))
        if d0 * d1 >= 0:
            continue  # same side — does not straddle the plane
        t = d0 / (d0 - d1) if abs(d0 - d1) > 1e-12 else 0.5
        crossing = v0 + t * (v1 - v0)
        if np.linalg.norm(crossing - c) > radius_ls:
            continue
        edge[crease_layer] = 1.0
        n_marked += 1

    if n_marked == 0:
        _log.debug("Joint ring '%s': no straddling edges found.", zone.label)
        bm.free()
        return False

    bm.to_mesh(retopo_obj.data)
    bm.free()
    retopo_obj.data.update()
    _log.info("Joint ring creased at '%s': %d edges marked.", zone.label, n_marked)
    return True


# ---------------------------------------------------------------------------
# Eye socket — hole creation + aligned patch weld
# ---------------------------------------------------------------------------

def _inject_eye_hole(
    retopo_obj,
    zone: SemanticZone,
    library: dict,
    sandbox_root: str,
    sculpt_obj,
    patch_category: str = "patches/eyes",
) -> bool:
    """Delete eye socket / mouth faces, collect boundary ring, append and weld patch."""
    import bmesh  # type: ignore
    from mathutils import Vector  # type: ignore

    patch_desc = _find_patch(library, patch_category)

    bm = bmesh.new()
    bm.from_mesh(retopo_obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    mw_inv = retopo_obj.matrix_world.inverted()
    center_ls = mw_inv @ Vector(zone.center.tolist())
    obj_scale = retopo_obj.matrix_world.to_scale()
    mean_scale = (abs(obj_scale.x) + abs(obj_scale.y) + abs(obj_scale.z)) / 3.0
    radius_ls = zone.radius / max(mean_scale, 1e-6)

    # The zone radius is derived from the dense sculpt mesh; the retopo mesh is
    # much coarser (each face can be wider than the raw zone radius).  Floor the
    # deletion radius at 2× the retopo mean edge length so we always capture at
    # least a few faces around the feature.
    bm.edges.ensure_lookup_table()
    sample_edges = bm.edges[:min(200, len(bm.edges))]
    if sample_edges:
        import numpy as _np
        mean_edge_ls = float(_np.mean([e.calc_length() for e in sample_edges]))
        radius_ls = max(radius_ls, 1.2 * mean_edge_ls)

    zone_faces = [
        f for f in bm.faces
        if (
            Vector([sum(v.co[i] for v in f.verts) / len(f.verts) for i in range(3)])
            - center_ls
        ).length < radius_ls
    ]

    if not zone_faces:
        _log.debug("No faces within zone '%s' radius.", zone.label)
        bm.free()
        return False

    # Cap deletion count so the resulting hole edge count matches the patch inlet.
    # For a quad mesh, deleting N faces creates approximately (N + 4) boundary edges;
    # solving for N: N = patch_inlet_count - 4.  This prevents count mismatches
    # that force the weld into the nearest-vert fallback path and create NM verts.
    inlet_edge_count = (patch_desc.get("inlet") or {}).get("edge_count", 0) if patch_desc else 0
    if inlet_edge_count >= 4:
        # For a convex run of N edge-connected quads, boundary edges ≈ 2N + 2.
        # Solving: N = (inlet_edge_count - 2) / 2
        # Use flood-fill from the nearest face so all N faces share at least
        # one edge — a "proximity sort then take top N" can include vertex-only
        # adjacent faces, which adds 4 extra boundary edges per gap.
        max_by_inlet = max(1, (inlet_edge_count - 2) // 2)
        if len(zone_faces) > max_by_inlet:
            def _face_centroid(f):
                return Vector([sum(v.co[i] for v in f.verts) / len(f.verts)
                                for i in range(3)])
            zone_faces_sorted = sorted(
                zone_faces, key=lambda f: (_face_centroid(f) - center_ls).length
            )
            seed = zone_faces_sorted[0]
            flood = [seed]
            flood_set = {seed.index}
            candidates = {f.index: f for f in zone_faces_sorted[1:]}
            frontier = [seed]
            while len(flood) < max_by_inlet and frontier:
                next_frontier = []
                for f in frontier:
                    for e in f.edges:
                        for adj in e.link_faces:
                            if adj.index in candidates and adj.index not in flood_set:
                                flood_set.add(adj.index)
                                flood.append(adj)
                                next_frontier.append(adj)
                                del candidates[adj.index]
                                if len(flood) >= max_by_inlet:
                                    break
                        if len(flood) >= max_by_inlet:
                            break
                    if len(flood) >= max_by_inlet:
                        break
                frontier = next_frontier
            zone_faces = flood

    # Safety guard: never delete more than 5% of the mesh in one zone.
    # A larger fraction almost always means the zone radius is miscalibrated.
    max_deletable = max(1, int(len(bm.faces) * 0.05))
    if len(zone_faces) > max_deletable:
        _log.warning(
            "Zone '%s' would delete %d/%d faces (>5%%); skipping — tune "
            "SEMANTIC_CONCAVITY_MIN_CLUSTER or zone radius.",
            zone.label, len(zone_faces), len(bm.faces),
        )
        bm.free()
        return False

    # Boundary verts: zone-face verts that also touch non-zone faces.
    # Collected BEFORE deletion in TOPOLOGICAL RING ORDER so the weld can
    # safely use a cyclic rotation — adjacent items in the list are adjacent
    # in the hole boundary ring, which prevents 3-face NM edges from forming
    # when an inlet ring edge maps to an interior retopo edge.
    zone_face_set = {f.index for f in zone_faces}

    # Edges that border the hole: 1 adjacent face in zone, 1 outside.
    ring_edges = []
    for f in zone_faces:
        for e in f.edges:
            if sum(1 for lf in e.link_faces if lf.index in zone_face_set) == 1:
                ring_edges.append(e)

    # Walk the ring edges to get ordered vert sequence.
    ring_adj: dict = {}
    for e in ring_edges:
        v0, v1 = e.verts[0].index, e.verts[1].index
        ring_adj.setdefault(v0, []).append(v1)
        ring_adj.setdefault(v1, []).append(v0)

    ordered_vi: list = []
    if ring_adj:
        start = min(ring_adj)
        ordered_vi = [start]
        prev = -1
        cur = start
        for _ in range(len(ring_adj) - 1):
            nexts = [v for v in ring_adj[cur] if v != prev]
            if not nexts:
                break
            nxt = nexts[0]
            ordered_vi.append(nxt)
            prev, cur = cur, nxt

    mw = retopo_obj.matrix_world
    boundary_verts_ws = [mw @ bm.verts[vi].co for vi in ordered_vi]

    n_deleted = len(zone_faces)
    bmesh.ops.delete(bm, geom=zone_faces, context="FACES")
    bm.to_mesh(retopo_obj.data)
    bm.free()
    retopo_obj.data.update()
    _log.info(
        "Concavity hole at zone '%s' (%s): %d faces removed, %d boundary verts.",
        zone.label, zone.zone_type, n_deleted, len(boundary_verts_ws),
    )

    if patch_desc is not None and boundary_verts_ws:
        _append_and_weld_patch(retopo_obj, zone, patch_desc, sandbox_root, boundary_verts_ws)

    return True


# ---------------------------------------------------------------------------
# Limb cap — boundary detection + optional cap patch
# ---------------------------------------------------------------------------

def _inject_limb_cap(
    retopo_obj,
    zone: SemanticZone,
    library: dict,
    sandbox_root: str,
    sculpt_obj,
) -> bool:
    """Cut a hole at the limb tip and weld a cap patch over it.

    QuadriFlow always produces a closed mesh, so there are no pre-existing open
    boundary edges at the limb end.  This function deletes the terminal faces
    (same approach as _inject_eye_hole) to create the hole, then welds a cap.
    """
    import bmesh  # type: ignore
    from mathutils import Vector  # type: ignore

    # Try to find a matching cap by probing the likely hole sizes first.
    # For caps we try stump_cap_8 (8 edges) and stump_cap_4 (4 edges).
    # The actual hole size is determined after face deletion; re-match below.
    patch_desc = _find_patch(library, "patches/caps")
    if patch_desc is None:
        _log.info("No 'patches/caps' in library for zone '%s'; skipping.", zone.label)
        return False

    bm = bmesh.new()
    bm.from_mesh(retopo_obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()

    mw = retopo_obj.matrix_world
    mw_inv = mw.inverted()
    center_ls = mw_inv @ Vector(zone.center.tolist())
    obj_scale = retopo_obj.matrix_world.to_scale()
    mean_scale = (abs(obj_scale.x) + abs(obj_scale.y) + abs(obj_scale.z)) / 3.0
    radius_ls = zone.radius / max(mean_scale, 1e-6)

    sample_edges = bm.edges[:min(200, len(bm.edges))]
    if sample_edges:
        import numpy as _np
        mean_edge_ls = float(_np.mean([e.calc_length() for e in sample_edges]))
        radius_ls = max(radius_ls, 1.2 * mean_edge_ls)

    zone_faces = [
        f for f in bm.faces
        if (
            Vector([sum(v.co[i] for v in f.verts) / len(f.verts) for i in range(3)])
            - center_ls
        ).length < radius_ls
    ]

    if not zone_faces:
        bm.free()
        _log.debug("No faces within cap zone '%s' radius.", zone.label)
        return False

    inlet_edge_count = (patch_desc.get("inlet") or {}).get("edge_count", 0)
    if inlet_edge_count >= 4:
        max_by_inlet = max(1, (inlet_edge_count - 2) // 2)
        if len(zone_faces) > max_by_inlet:
            def _fc(f):
                return Vector([sum(v.co[i] for v in f.verts)/len(f.verts) for i in range(3)])
            zone_faces_sorted = sorted(zone_faces, key=lambda f: (_fc(f)-center_ls).length)
            seed = zone_faces_sorted[0]
            flood = [seed]; flood_set = {seed.index}
            candidates = {f.index: f for f in zone_faces_sorted[1:]}
            frontier = [seed]
            while len(flood) < max_by_inlet and frontier:
                nf = []
                for ff in frontier:
                    for e in ff.edges:
                        for adj in e.link_faces:
                            if adj.index in candidates and adj.index not in flood_set:
                                flood_set.add(adj.index); flood.append(adj)
                                nf.append(adj); del candidates[adj.index]
                                if len(flood) >= max_by_inlet: break
                        if len(flood) >= max_by_inlet: break
                    if len(flood) >= max_by_inlet: break
                frontier = nf
            zone_faces = flood

    max_deletable = max(1, int(len(bm.faces) * 0.05))
    if len(zone_faces) > max_deletable:
        _log.warning("Cap zone '%s' would delete >5%% of mesh; skipping.", zone.label)
        bm.free()
        return False

    # Collect boundary ring (topological order) before deletion.
    zone_face_set = {f.index for f in zone_faces}
    ring_edges_pre = []
    for f in zone_faces:
        for e in f.edges:
            if sum(1 for lf in e.link_faces if lf.index in zone_face_set) == 1:
                ring_edges_pre.append(e)

    ring_adj_pre: dict = {}
    for e in ring_edges_pre:
        v0, v1 = e.verts[0].index, e.verts[1].index
        ring_adj_pre.setdefault(v0, []).append(v1)
        ring_adj_pre.setdefault(v1, []).append(v0)

    ordered_vi: list = []
    if ring_adj_pre:
        start = min(ring_adj_pre)
        ordered_vi = [start]; prev = -1; cur = start
        for _ in range(len(ring_adj_pre) - 1):
            nexts = [v for v in ring_adj_pre[cur] if v != prev]
            if not nexts: break
            ordered_vi.append(nexts[0]); prev, cur = cur, nexts[0]

    boundary_verts_ws = [mw @ bm.verts[vi].co for vi in ordered_vi]

    bmesh.ops.delete(bm, geom=zone_faces, context="FACES")
    bm.to_mesh(retopo_obj.data)
    bm.free()
    retopo_obj.data.update()

    n_boundary = len(boundary_verts_ws)
    if n_boundary == 0:
        return False

    # Re-match cap patch to the actual hole size.
    matched = _find_patch(library, "patches/caps", edge_count=n_boundary)
    if matched is None:
        matched = patch_desc  # use whatever we found earlier
    if matched is None:
        return False

    _log.info(
        "Cap zone '%s': %d boundary verts; welding cap '%s'.",
        zone.label, n_boundary, matched.get("id"),
    )
    _append_and_weld_patch(retopo_obj, zone, matched, sandbox_root, boundary_verts_ws)
    return True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_patch(library: dict, category_prefix: str, edge_count: int = 0):
    """Return the best library entry whose category starts with ``category_prefix``.

    If ``edge_count`` is non-zero, prefer an entry whose inlet edge_count matches.
    Falls back to the first entry in the category if no exact match exists.
    """
    first_match = None
    for _tid, desc in library.items():
        if not desc.get("category", "").startswith(category_prefix):
            continue
        if first_match is None:
            first_match = desc
        if edge_count and (desc.get("inlet") or {}).get("edge_count") == edge_count:
            return desc
    return first_match


def _append_and_weld_patch(
    retopo_obj,
    zone: SemanticZone,
    patch_desc: dict,
    sandbox_root: str,
    boundary_verts_ws: list,
) -> None:
    """Append a library patch, align its inlet ring, and weld it to the hole boundary.

    Uses the same align → weld sequence as ``stitcher.place_patch_chain`` so
    that the subsequent ``finalize_retopo`` merge_by_distance pass closes the
    seam at zero gap.
    """
    from .library import append_template  # type: ignore
    from mathutils import Vector  # type: ignore

    blend_path = patch_desc.get("_blend_path")
    patch_id   = patch_desc.get("id") or "patch"
    if not blend_path:
        _log.warning("Patch '%s' has no '_blend_path'; cannot append.", patch_id)
        return

    try:
        patch_obj = append_template(blend_path, patch_id, sandbox_root)
    except Exception as exc:
        _log.error("Failed to append patch '%s': %s", patch_id, exc)
        return

    # Place patch at zone centre, bake transforms, then snap inlet verts to the
    # hole boundary using a direct in-place weld that never reads matrix_world.
    # matrix_world is STALE in scripted contexts (cached before depsgraph fires),
    # so _weld_patch_inlet_to_boundary (which reads mw @ v.co) would compute
    # wrong snap positions.  After transform_apply, local coords == world coords,
    # so we can read/write v.co directly.
    import bpy as _bpy  # type: ignore
    import math as _math
    import numpy as _np
    from mathutils import Vector as _Vec

    patch_obj.location = Vector(zone.center.tolist())
    _bpy.ops.object.select_all(action="DESELECT")
    patch_obj.select_set(True)
    _bpy.context.view_layer.objects.active = patch_obj
    _bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    # After apply: v.co is in world space (local == world, no matrix needed).

    # Identify the inlet ring by finding the patch's boundary loop that is
    # closest to zone.center in world space.  After transform_apply, all vert
    # coords are in world space, so the inlet ring (placed at zone.center) is
    # the nearest boundary loop.  This is more robust than relying on vertex
    # groups (e.g. mouth_loop_8 has BOUND_inlet incorrectly mixing boundary
    # and interior verts from both boundary loops).
    import bmesh as _bm_p
    bm_p = _bm_p.new()
    bm_p.from_mesh(patch_obj.data)
    bm_p.edges.ensure_lookup_table()
    bm_p.verts.ensure_lookup_table()

    # Collect all patch boundary loops (connected components of boundary edges).
    p_bi = {e.index for e in bm_p.edges if len(e.link_faces) < 2}
    p_vis: set = set(); p_loops: list = []
    for s in p_bi:
        if s in p_vis:
            continue
        lp: list = []; q = [s]
        while q:
            ei = q.pop()
            if ei in p_vis:
                continue
            p_vis.add(ei); lp.append(ei)
            for pv in bm_p.edges[ei].verts:
                for ne in pv.link_edges:
                    if ne.index in p_bi and ne.index not in p_vis:
                        q.append(ne.index)
        if lp:
            vi_set = {bm_p.edges[ei].verts[k].index for ei in lp for k in range(2)}
            ctr = sum((_Vec(bm_p.verts[vi].co[:]) for vi in vi_set), _Vec()) / len(vi_set)
            p_loops.append((lp, vi_set, ctr))

    bm_p.free()

    if not p_loops:
        _log.warning("Patch '%s' has no boundary loops; skipping weld.", patch_id)
        return

    # Inlet loop = closest to zone.center (all coords are world-space after apply).
    zone_c_ws = _Vec(zone.center.tolist())
    p_loops.sort(key=lambda x: (x[2] - zone_c_ws).length)
    _inlet_loop_edges, inlet_loop_vi, _inlet_ctr = p_loops[0]

    if len(inlet_loop_vi) != len(boundary_verts_ws):
        _log.warning(
            "Patch '%s' inlet loop size %d != hole boundary size %d; "
            "falling back to nearest-vert.",
            patch_id, len(inlet_loop_vi), len(boundary_verts_ws),
        )
        # Nearest-vert fallback (count mismatch).
        bound_list = list(boundary_verts_ws)
        for vi in inlet_loop_vi:
            v_ws = _Vec(patch_obj.data.vertices[vi].co[:])
            nearest = min(bound_list, key=lambda b, w=v_ws: (b - w).length_squared)
            patch_obj.data.vertices[vi].co = nearest
        patch_obj.data.update()
        return

    # Build ring adjacency using ONLY the boundary edges of the inlet loop.
    # Interior edges (2+ faces) between inlet-loop verts are chord connections
    # that must NOT be included — they would create NM topology after the weld.
    # bm_p was freed; rebuild briefly just for edge face-count lookup.
    bm_p2 = _bm_p.new()
    bm_p2.from_mesh(patch_obj.data)
    bm_p2.edges.ensure_lookup_table()

    loop_adj_d: dict = {}
    for e in bm_p2.edges:
        if len(e.link_faces) != 1:
            continue  # skip interior edges
        v0, v1 = e.verts[0].index, e.verts[1].index
        if v0 in inlet_loop_vi and v1 in inlet_loop_vi:
            loop_adj_d.setdefault(v0, []).append(v1)
            loop_adj_d.setdefault(v1, []).append(v0)

    bm_p2.free()

    if not loop_adj_d:
        _log.warning("Patch '%s': no boundary ring edges in inlet loop; skipping weld.", patch_id)
        return

    i_start = min(loop_adj_d)
    ordered_vi: list = [i_start]
    i_prev = -1; i_cur = i_start
    for _ in range(len(loop_adj_d) - 1):
        nexts = [v for v in loop_adj_d[i_cur] if v != i_prev]
        if not nexts:
            break
        i_next = nexts[0]
        ordered_vi.append(i_next)
        i_prev, i_cur = i_cur, i_next

    n = len(ordered_vi)
    bound = list(boundary_verts_ws)  # topological ring order from _inject_eye_hole

    if n != len(bound):
        _log.warning(
            "Patch '%s' clean ring size %d != hole size %d; skipping.",
            patch_id, n, len(bound),
        )
        return

    # Collect world-space positions of the inlet ring verts.
    inlet_ws = [_Vec(patch_obj.data.vertices[vi].co[:]) for vi in ordered_vi]
    inlet_rev = list(reversed(inlet_ws))
    vi_rev = list(reversed(ordered_vi))

    best_off, best_cost, best_vi = 0, float("inf"), ordered_vi
    for cand_ws, cand_vi in ((inlet_ws, ordered_vi), (inlet_rev, vi_rev)):
        for off in range(n):
            cost = sum((bound[i] - cand_ws[(i + off) % n]).length for i in range(n))
            if cost < best_cost:
                best_cost, best_off, best_vi = cost, off, cand_vi

    for j, vi in enumerate(best_vi):
        patch_obj.data.vertices[vi].co = bound[(j - best_off) % n]

    patch_obj.data.update()
    _log.info("Patch '%s' welded at zone '%s'.", patch_id, zone.label)


def _append_patch_at_center(retopo_obj, zone: SemanticZone, patch_desc: dict, sandbox_root: str) -> None:
    """Append a library patch at the zone center (no weld — used for caps)."""
    from .library import append_template  # type: ignore
    from mathutils import Vector  # type: ignore

    blend_path = patch_desc.get("_blend_path")
    patch_id   = patch_desc.get("id") or "patch"
    if not blend_path:
        _log.warning("Patch '%s' has no '_blend_path'; cannot append.", patch_id)
        return

    try:
        patch_obj = append_template(blend_path, patch_id, sandbox_root)
    except Exception as exc:
        _log.error("Failed to append patch '%s': %s", patch_id, exc)
        return

    patch_obj.location = Vector(zone.center.tolist())
    _log.info("Patch '%s' appended at zone '%s'.", patch_id, zone.label)
