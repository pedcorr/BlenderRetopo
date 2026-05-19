"""Step 13 — patch placement, join, and finalize.

``place_patch_chain`` puts each patch from a filled seam onto the
sculpt, pre-rotating to the cross-field flow direction. The system-
wide finalize pass joins all templates and patches, runs a single
Shrinkwrap so floating-point drift cannot accumulate from per-piece
applications, and merges duplicate vertices along stitched
boundaries.
"""

from __future__ import annotations

from . import constants
from .compat import join_objects, merge_by_distance
from .deformer import shrinkwrap_to_sculpt
from .library import append_template
from .logging_setup import get_logger
from .seam import Seam, SeamGraph, SeamState, get_boundary_verts

_log = get_logger("stitcher")


def place_patch_chain(
    seam: Seam,
    graph: SeamGraph,
    library: dict,
    sandbox_root: str,
    sculpt_obj,
    offset: float = constants.SHRINKWRAP_OFFSET,
) -> list:
    """Append each patch in ``seam.patch_chain``, orient, and shrinkwrap."""
    from mathutils import Vector  # type: ignore

    if seam.state.value != "filled":
        return []

    node_a_obj = graph.nodes.get(seam.node_a)
    bound_verts_a = get_boundary_verts(node_a_obj, seam.boundary_a) if seam.boundary_a else []
    if not bound_verts_a:
        _log.warning("Seam '%s' has no boundary A verts; skipping.", seam.seam_id)
        return []

    # Guard against caps for unreasonably large rings (symptom of a single
    # huge template covering a complex body).  A ring radius > 1.5 units
    # typically means the template was scaled to cover the whole figure rather
    # than one body part — placing a cap there creates large flat planes that
    # look like a disc floating over the mesh.  Leave the boundary open; the
    # artist can see and close it manually once the parts are properly split.
    if seam.node_b is None:  # cap seam only
        from mathutils import Vector  # type: ignore  (already imported below, but needed here)
        ring_centroid = sum(bound_verts_a, Vector()) / len(bound_verts_a)
        ring_radius = sum((v - ring_centroid).length for v in bound_verts_a) / len(bound_verts_a)
        if ring_radius > constants.MAX_CAP_RING_RADIUS:
            _log.warning(
                "Cap seam '%s' ring radius %.2f > MAX_CAP_RING_RADIUS %.2f — "
                "skipping (template covers too large an area; add vertex groups "
                "to segment the mesh).",
                seam.seam_id, ring_radius, constants.MAX_CAP_RING_RADIUS,
            )
            return []

    gap_center = Vector((0.0, 0.0, 0.0))
    for v in bound_verts_a:
        gap_center += v
    gap_center /= len(bound_verts_a)

    if seam.node_b:
        node_b_obj = graph.nodes.get(seam.node_b)
        bound_verts_b = get_boundary_verts(node_b_obj, seam.boundary_b) if seam.boundary_b else []
        if bound_verts_b:
            mid_b = Vector((0.0, 0.0, 0.0))
            for v in bound_verts_b:
                mid_b += v
            mid_b /= len(bound_verts_b)
            gap_center = (gap_center + mid_b) / 2.0

    placed: list = []
    for patch_id in seam.patch_chain:
        desc = library.get(patch_id)
        if not desc:
            _log.warning(
                "Seam '%s' references missing patch '%s'; skipping.",
                seam.seam_id,
                patch_id,
            )
            continue
        try:
            patch_obj = append_template(desc["_blend_path"], patch_id, sandbox_root)
        except Exception as exc:
            _log.error("Failed to append patch '%s': %s", patch_id, exc)
            continue
        patch_obj.location = gap_center
        if seam.flow_direction is not None:
            orient_patch_to_field(patch_obj, seam.flow_direction)
        _align_patch_inlet_to_boundary(patch_obj, desc, bound_verts_a)
        # Caps are positioned purely by ring geometry — skip shrinkwrap which
        # produces incorrect projections when the template ring is wider than
        # the sculpt's cross-section footprint.  The _weld step that follows
        # sets inlet verts to exact boundary positions; the non-inlet (interior)
        # cap verts are placed at the boundary centroid which gives correct
        # manifold topology even if not on the sculpt surface.
        _weld_patch_inlet_to_boundary(patch_obj, desc, bound_verts_a)
        _place_cap_interior_at_centroid(patch_obj, desc, bound_verts_a)
        placed.append(patch_obj)

    return placed


def _align_patch_inlet_to_boundary(patch_obj, patch_desc, bound_verts_a) -> None:
    """Translate and scale patch so its inlet loop sits on the template boundary ring.

    Without this, the cap is only roughly centered at the boundary centroid.
    The inlet loop ends up offset from the template boundary loop, so
    merge_by_distance cannot close the seam after finalize.
    """
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore

    inlet_info = patch_desc.get("inlet") or {}
    inlet_vg_name = inlet_info.get("boundary")
    if not inlet_vg_name or not bound_verts_a:
        return

    # Template boundary centroid and mean radius (world space).
    tmpl_centroid = sum(bound_verts_a, Vector()) / len(bound_verts_a)
    tmpl_radius = sum((v - tmpl_centroid).length for v in bound_verts_a) / len(bound_verts_a)
    if tmpl_radius < 1e-6:
        return

    bpy.context.view_layer.update()

    # Step 1 — translate so inlet centroid coincides with template boundary centroid.
    inlet_verts = get_boundary_verts(patch_obj, inlet_vg_name)
    if not inlet_verts:
        _log.warning(
            "Patch '%s' has no verts in inlet group '%s'; skipping alignment.",
            patch_obj.name, inlet_vg_name,
        )
        return
    inlet_centroid = sum(inlet_verts, Vector()) / len(inlet_verts)
    patch_obj.location += tmpl_centroid - inlet_centroid
    bpy.context.view_layer.update()

    # Step 2 — uniform scale so inlet radius matches template boundary radius.
    inlet_verts2 = get_boundary_verts(patch_obj, inlet_vg_name)
    if not inlet_verts2:
        return
    inlet_centroid2 = sum(inlet_verts2, Vector()) / len(inlet_verts2)
    inlet_radius = sum((v - inlet_centroid2).length for v in inlet_verts2) / len(inlet_verts2)
    if inlet_radius < 1e-6:
        return
    sf = tmpl_radius / inlet_radius
    patch_obj.scale = (patch_obj.scale[0] * sf, patch_obj.scale[1] * sf, patch_obj.scale[2] * sf)
    bpy.context.view_layer.update()


def _place_cap_interior_at_centroid(patch_obj, patch_desc, bound_verts_a) -> None:
    """Move non-inlet (interior) cap verts to the boundary ring centroid.

    After the inlet ring is welded to the boundary the cap's interior verts
    (e.g. the pole/center of a quad-star cap) sit wherever the cap was
    originally placed.  This snaps them to the centroid of the boundary ring
    so the cap lies flat across the opening rather than projecting outward at
    an arbitrary angle.
    """
    from mathutils import Vector  # type: ignore

    inlet_info = patch_desc.get("inlet") or {}
    inlet_vg_name = inlet_info.get("boundary")
    if not inlet_vg_name or not bound_verts_a:
        return
    vg = patch_obj.vertex_groups.get(inlet_vg_name)
    if vg is None:
        return

    centroid_ws = sum(bound_verts_a, Vector()) / len(bound_verts_a)

    vg_index = vg.index
    mw = patch_obj.matrix_world
    mw_inv = mw.inverted()
    inlet_indices = {
        v.index for v in patch_obj.data.vertices
        if any(g.group == vg_index for g in v.groups)
    }
    for v in patch_obj.data.vertices:
        if v.index not in inlet_indices:
            v.co = mw_inv @ centroid_ws
    patch_obj.data.update()


def _weld_patch_inlet_to_boundary(patch_obj, patch_desc, bound_verts_a) -> None:
    """Snap each inlet vertex to the corresponding template boundary vertex.

    Uses angular-order ring matching so the mapping is always bijective
    (1 cap vert : 1 template vert).  Nearest-vert matching fails when the
    two rings are rotated relative to each other — multiple cap verts snap
    to the same template vert, leaving the others as open boundary edges.

    Called after shrinkwrap so both rings are already on the sculpt surface.
    After this, merge_by_distance in finalize closes the seam at zero gap.
    """
    import math
    from mathutils import Vector  # type: ignore

    inlet_info = patch_desc.get("inlet") or {}
    inlet_vg_name = inlet_info.get("boundary")
    if not inlet_vg_name or not bound_verts_a:
        return
    vg = patch_obj.vertex_groups.get(inlet_vg_name)
    if vg is None:
        return

    vg_index = vg.index
    mw = patch_obj.matrix_world
    mw_inv = mw.inverted()

    # Collect inlet verts (index, world-space position).
    inlet = [
        (v.index, mw @ v.co)
        for v in patch_obj.data.vertices
        if any(g.group == vg_index for g in v.groups)
    ]
    if not inlet or len(inlet) != len(bound_verts_a):
        # Count mismatch — fall back to nearest-vert matching.
        for vi, world_v in inlet:
            nearest = min(bound_verts_a, key=lambda b, wv=world_v: (b - wv).length_squared)
            patch_obj.data.vertices[vi].co = mw_inv @ nearest
        patch_obj.data.update()
        return

    # Sort both rings by angle around their centroid in the plane of the ring.
    def _sort_ring(verts):
        c = sum(verts, Vector()) / len(verts)
        # Dominant plane: use the two largest spread axes.
        import numpy as np
        pts = np.array([[v.x, v.y, v.z] for v in verts])
        centered = pts - pts.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        u_ax = Vector(vh[0])
        v_ax = Vector(vh[1])
        return c, sorted(verts, key=lambda p: math.atan2((p - c).dot(v_ax), (p - c).dot(u_ax)))

    bound_c, bound_sorted = _sort_ring(list(bound_verts_a))
    inlet_ws = [ws for _, ws in inlet]
    inlet_c, inlet_sorted_ws = _sort_ring(inlet_ws)

    # Match by closest starting angle to minimise total weld distance.
    n = len(bound_sorted)
    best_offset, best_cost = 0, float("inf")
    for offset in range(n):
        cost = sum(
            (bound_sorted[(i + offset) % n] - inlet_sorted_ws[i]).length
            for i in range(n)
        )
        if cost < best_cost:
            best_cost = cost
            best_offset = offset

    # Build inlet_ws → target mapping.
    ws_to_target = {
        id(inlet_sorted_ws[i]): bound_sorted[(i + best_offset) % n]
        for i in range(n)
    }

    # Apply: match each (inlet index, world_pos) to its target.
    inlet_ws_ids = {id(ws): vi for vi, ws in inlet}
    for ws_id, vi in inlet_ws_ids.items():
        target = ws_to_target.get(ws_id)
        if target is not None:
            patch_obj.data.vertices[vi].co = mw_inv @ target

    patch_obj.data.update()


def orient_patch_to_field(patch_obj, flow_direction) -> None:
    """Pre-rotate patch primary axis (+Y local) to the field flow direction."""
    import bpy  # type: ignore
    from mathutils import Vector  # type: ignore

    rot = Vector((0.0, 1.0, 0.0)).rotation_difference(flow_direction)
    patch_obj.rotation_mode = "QUATERNION"
    patch_obj.rotation_quaternion = rot
    bpy.context.view_layer.update()


def weld_direct_seam(seam: Seam, graph: SeamGraph) -> None:
    """Weld two boundary rings directly when no transition patch is needed.

    Called for identity seams (same edge count, empty patch chain) where
    two already-placed template objects share a boundary that should be
    merged.  Moves each vertex in boundary_a to its angularly-matched
    counterpart in boundary_b so merge_by_distance in finalize closes
    the joint at zero gap.
    """
    import math
    from mathutils import Vector  # type: ignore
    import numpy as np

    obj_a = graph.nodes.get(seam.node_a)
    obj_b = graph.nodes.get(seam.node_b)
    if obj_a is None or obj_b is None or not seam.boundary_a or not seam.boundary_b:
        return

    bound_verts_a = get_boundary_verts(obj_a, seam.boundary_a)
    bound_verts_b = get_boundary_verts(obj_b, seam.boundary_b)
    if not bound_verts_a or not bound_verts_b:
        return

    # Sort both rings by angle so we match by angular position.
    def _sort_ring(verts):
        c = sum(verts, Vector()) / len(verts)
        pts = np.array([[v.x, v.y, v.z] for v in verts])
        centered = pts - pts.mean(axis=0)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        u_ax = Vector(vh[0]); v_ax = Vector(vh[1])
        return c, sorted(verts, key=lambda p: math.atan2((p - c).dot(v_ax), (p - c).dot(u_ax)))

    _ca, sorted_a = _sort_ring(bound_verts_a)
    _cb, sorted_b = _sort_ring(bound_verts_b)
    n = min(len(sorted_a), len(sorted_b))

    # Choose the angular offset that minimises total weld distance.
    best_offset, best_cost = 0, float("inf")
    for offset in range(n):
        cost = sum((sorted_a[i] - sorted_b[(i + offset) % n]).length for i in range(n))
        if cost < best_cost:
            best_cost = cost; best_offset = offset

    # Move obj_b (the child / more-distal part) to obj_a (the parent / more-central
    # part) positions.  Moving the smaller/more-distal template keeps the parent
    # template geometry undistorted, which matters because the parent's other
    # boundary (e.g. torso top) feeds adjacent seams and caps.  Distorting the
    # parent's quads can propagate bad topology to unrelated seam areas.
    vg_b = obj_b.vertex_groups.get(seam.boundary_b)
    if vg_b is None:
        return
    vg_idx_b = vg_b.index
    mw_b = obj_b.matrix_world
    mw_b_inv = mw_b.inverted()

    b_verts_with_idx = [
        (v.index, mw_b @ v.co)
        for v in obj_b.data.vertices
        if any(g.group == vg_idx_b for g in v.groups)
    ]
    _c2, b_sorted_indexed = _sort_ring_indexed(b_verts_with_idx)

    for i, (vi, _ws) in enumerate(b_sorted_indexed[:n]):
        target_ws = sorted_a[(i + best_offset) % n]
        obj_b.data.vertices[vi].co = mw_b_inv @ target_ws
    obj_b.data.update()
    _log.info("Direct-welded seam '%s' (%d vert pairs).", seam.seam_id, n)


def _sort_ring_indexed(verts_with_idx):
    """Sort (index, world_pos) pairs by angle around ring centroid."""
    import math, numpy as np
    from mathutils import Vector  # type: ignore

    ws = [ws for _, ws in verts_with_idx]
    c = sum(ws, Vector()) / len(ws)
    pts = np.array([[v.x, v.y, v.z] for v in ws])
    centered = pts - pts.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    u_ax = Vector(vh[0]); v_ax = Vector(vh[1])
    return c, sorted(
        verts_with_idx,
        key=lambda iv: math.atan2((iv[1] - c).dot(v_ax), (iv[1] - c).dot(u_ax))
    )


def finalize_retopo(graph: SeamGraph, patch_objects: list, sculpt_obj, merge_dist: float = constants.MERGE_DISTANCE):
    """Join everything, bridge direct-seam gaps, then merge doubles."""
    import bpy  # type: ignore
    import bmesh  # type: ignore

    all_objects: list = list(graph.nodes.values()) + list(patch_objects)
    all_objects = [o for o in all_objects if o is not None and o.name in bpy.data.objects]
    if not all_objects:
        raise RuntimeError("finalize_retopo called with no objects to join.")

    # Record world-space ring positions for direct-weld seams BEFORE join so we
    # can locate them by position in the merged bmesh afterward.
    direct_bridges: list = []
    for seam in graph.seams:
        if seam.node_b is None or seam.patch_chain:
            continue
        if seam.state.value != "filled":
            continue
        obj_a = graph.nodes.get(seam.node_a)
        obj_b = graph.nodes.get(seam.node_b)
        if obj_a is None or obj_b is None:
            continue
        ring_a = get_boundary_verts(obj_a, seam.boundary_a) if seam.boundary_a else []
        ring_b = get_boundary_verts(obj_b, seam.boundary_b) if seam.boundary_b else []
        if ring_a and ring_b:
            direct_bridges.append((seam.seam_id, list(ring_a), list(ring_b)))

    active = all_objects[0]
    others = all_objects[1:]
    join_objects(active, others)

    retopo_obj = active
    retopo_obj.name = "MelioraRetopo_Result"

    # Merge co-located cap/patch seam verts (does not touch the open direct-seam rings).
    merge_by_distance(retopo_obj, merge_dist)

    # Bridge each direct-seam gap with bridge_loops — produces all-quad strips even
    # when the two rings have different centroids (e.g. torso at X=0, leg at X=0.3).
    # Co-location welding would distort the leg quads and leave triangular faces.
    if direct_bridges:
        bm = bmesh.new()
        bm.from_mesh(retopo_obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        mw_inv = retopo_obj.matrix_world.inverted()

        def _find_boundary_edges(ring_ws, tol=0.015):
            local_targets = [mw_inv @ ws for ws in ring_ws]
            ring_verts = set()
            for target in local_targets:
                best = min(bm.verts, key=lambda v: (v.co - target).length_squared)
                if (best.co - target).length < tol:
                    ring_verts.add(best)
            return [
                e for e in bm.edges
                if e.verts[0] in ring_verts and e.verts[1] in ring_verts
                and len(e.link_faces) < 2
            ]

        for seam_id, ring_a_ws, ring_b_ws in direct_bridges:
            edges_a = _find_boundary_edges(ring_a_ws)
            edges_b = _find_boundary_edges(ring_b_ws)
            if not edges_a or not edges_b:
                _log.warning(
                    "Bridge seam '%s': boundary edges not found (a=%d, b=%d); skipping.",
                    seam_id, len(edges_a), len(edges_b),
                )
                continue
            if len(edges_a) != len(edges_b):
                _log.warning(
                    "Bridge seam '%s': ring size mismatch (%d vs %d); skipping.",
                    seam_id, len(edges_a), len(edges_b),
                )
                continue
            try:
                result = bmesh.ops.bridge_loops(
                    bm, edges=edges_a + edges_b,
                    use_pairs=False, use_cyclic=False,
                    use_merge=False, merge_factor=0, twist_offset=0,
                )
                _log.info(
                    "Bridged seam '%s': %d new quads.",
                    seam_id, len(result.get("faces", [])),
                )
            except Exception as exc:
                _log.error("bridge_loops failed for seam '%s': %s", seam_id, exc)

        bm.to_mesh(retopo_obj.data)
        bm.free()
        retopo_obj.data.update()

    _log.info("Finalized retopo as '%s'.", retopo_obj.name)
    return retopo_obj
