"""Step 11 — seam graph construction.

For every placed template we look up its stitch targets in the
library, find the corresponding boundary on the partner template,
and emit a ``Seam`` entry. Boundaries without a matched partner emit
a cap seam (node_b = None) — these will be terminated by a stump
cap from the patch library at solve time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .logging_setup import get_logger

_log = get_logger("seam")


class SeamState(Enum):
    OPEN = "open"
    FILLED = "filled"
    MERGED = "merged"
    UNRESOLVABLE = "unresolvable"


@dataclass
class Seam:
    """One boundary-to-boundary join request."""

    seam_id: str
    node_a: str
    node_b: Optional[str]
    boundary_a: Optional[str]
    boundary_b: Optional[str]
    edge_count_a: int
    edge_count_b: Optional[int]
    state: SeamState = SeamState.OPEN
    patch_chain: list[str] = field(default_factory=list)
    gap_samples: list = field(default_factory=list)
    flow_direction: object = None
    patch_rotation: Optional[float] = None
    note: str = ""


@dataclass
class SeamGraph:
    nodes: dict
    seams: list[Seam] = field(default_factory=list)


def build_seam_graph(manifest: dict, library: dict, placed_objects: dict, all_samples: list) -> SeamGraph:
    """Construct the open seam graph for the current part placement.

    Two-pass approach:
    1. Resolve all part-to-part seams and record which (part, boundary_group)
       pairs are claimed.
    2. Create cap seams only for boundaries NOT already claimed by a
       part-to-part seam, preventing redundant caps alongside real joins.

    Stitch-target fuzzy matching: a target name like "leg_upper" also
    matches manifest keys with side suffixes ("leg_upper_l", "leg_upper_r")
    so bilateral rigs don't require both sides listed explicitly.
    """
    graph = SeamGraph(nodes=placed_objects, seams=[])
    seen: set[tuple[str, ...]] = set()
    claimed: set[tuple[str, str]] = set()  # (part_name, bound_group)

    for part_name, entry in manifest.items():
        desc = library.get(entry.template_id, {}) if entry.template_id else {}
        stitch = desc.get("stitch_targets") or {}
        bounds = desc.get("boundaries") or {}

        for bound_key, targets in stitch.items():
            bound_group = bounds.get(bound_key)
            if bound_group is None:
                continue

            placed_obj_a = placed_objects.get(part_name)
            if placed_obj_a is None:
                continue
            edge_count = get_boundary_edge_count(placed_obj_a, bound_group)

            matched_target: Optional[str] = None
            target_bound_group: Optional[str] = None
            target_edge_count: Optional[int] = None
            gap_samples: list = []

            # Resolve targets — exact match first, then fuzzy (side suffixes).
            resolved_targets: list[str] = []
            for target in targets:
                if target in manifest:
                    resolved_targets.append(target)
                else:
                    # Fuzzy: "leg_upper" matches "leg_upper_l", "leg_upper_r".
                    fuzzy = [
                        k for k in manifest
                        if k == target
                        or k.startswith(target + "_")
                        or k.startswith(target + ".")
                    ]
                    resolved_targets.extend(fuzzy)

            for target in resolved_targets:
                # Dedup on the physical boundary-group pair so that processing
                # the same connection from A→B and B→A produces only one seam.
                target_desc_pre = library.get(manifest[target].template_id, {})
                target_stitch_pre = target_desc_pre.get("stitch_targets") or {}
                target_bound_key_pre = find_connecting_boundary(target_stitch_pre, part_name)
                target_bound_group_pre = (
                    (target_desc_pre.get("boundaries") or {}).get(target_bound_key_pre)
                    if target_bound_key_pre else None
                )
                phys_key = tuple(sorted([
                    f"{part_name}/{bound_group}",
                    f"{target}/{target_bound_group_pre or bound_key}",
                ]))
                if phys_key in seen:
                    matched_target = target  # already covered
                    break
                seen.add(phys_key)

                target_desc = library.get(manifest[target].template_id, {})
                target_stitch = target_desc.get("stitch_targets") or {}
                target_bound_key = find_connecting_boundary(target_stitch, part_name)
                if target_bound_key is None:
                    continue
                target_bound_group = (target_desc.get("boundaries") or {}).get(target_bound_key)
                if target_bound_group is None:
                    continue

                if target == part_name and target_bound_group == bound_group:
                    continue  # skip self-seam
                placed_obj_b = placed_objects.get(target)
                if placed_obj_b is None:
                    continue
                target_edge_count = get_boundary_edge_count(placed_obj_b, target_bound_group)
                gap_samples = collect_gap_samples(
                    placed_obj_a, bound_group, placed_obj_b, target_bound_group, all_samples
                )
                # Refuse if the target boundary is already taken by another seam.
                if (target, target_bound_group) in claimed:
                    _log.info(
                        "Part '%s' boundary '%s' already claimed; "
                        "skipping '%s' connection.",
                        target, target_bound_group, part_name,
                    )
                    break  # leave matched_target=None → will become a cap seam
                matched_target = target
                break

            if matched_target is None:
                # Cap seam — deferred to second pass.
                pass
            else:
                if target_bound_group is None:
                    continue  # already counted via 'seen' dedup
                claimed.add((part_name, bound_group))
                claimed.add((matched_target, target_bound_group))
                graph.seams.append(
                    Seam(
                        seam_id=f"{part_name}<->{matched_target}@{bound_key}",
                        node_a=part_name,
                        node_b=matched_target,
                        boundary_a=bound_group,
                        boundary_b=target_bound_group,
                        edge_count_a=edge_count,
                        edge_count_b=target_edge_count or 0,
                        state=SeamState.OPEN,
                        gap_samples=gap_samples,
                    )
                )

    # Second pass — emit cap seams only for unclaimed boundaries.
    for part_name, entry in manifest.items():
        desc = library.get(entry.template_id, {}) if entry.template_id else {}
        stitch = desc.get("stitch_targets") or {}
        bounds = desc.get("boundaries") or {}

        placed_obj_a = placed_objects.get(part_name)
        if placed_obj_a is None:
            continue

        for bound_key, targets in stitch.items():
            bound_group = bounds.get(bound_key)
            if bound_group is None:
                continue
            if (part_name, bound_group) in claimed:
                continue  # already handled by a part-to-part seam
            edge_count = get_boundary_edge_count(placed_obj_a, bound_group)
            graph.seams.append(
                Seam(
                    seam_id=f"{part_name}_{bound_key}_cap",
                    node_a=part_name,
                    node_b=None,
                    boundary_a=bound_group,
                    boundary_b=None,
                    edge_count_a=edge_count,
                    edge_count_b=None,
                    state=SeamState.OPEN,
                )
            )

    _log.info("Built seam graph with %d seams.", len(graph.seams))
    return graph


def find_connecting_boundary(stitch_targets: dict, looking_for_name: str) -> Optional[str]:
    """Return the boundary key on the partner template that mentions us."""
    lower = looking_for_name.lower()
    for bound_key, targets in stitch_targets.items():
        for target in targets:
            if target == looking_for_name or target.lower() in lower or lower in target.lower():
                return bound_key
    return None


def collect_gap_samples(obj_a, bound_a: str, obj_b, bound_b: str, all_samples: list) -> list:
    """Return FaceSamples inside the bounding sphere of the join region."""
    from mathutils import Vector  # type: ignore

    verts_a = get_boundary_verts(obj_a, bound_a)
    verts_b = get_boundary_verts(obj_b, bound_b) if obj_b else []
    combined = verts_a + verts_b
    if not combined:
        return []
    centroid = Vector((0.0, 0.0, 0.0))
    for v in combined:
        centroid += v
    centroid /= len(combined)
    radius = max((v - centroid).length for v in combined) * 1.5
    return [s for s in all_samples if (s.position - centroid).length < radius]


def get_boundary_edge_count(obj, vg_name: str) -> int:
    """Return the number of *edges* in a boundary loop.

    The spec's reference impl returned vertex count, which happens to
    equal edge count for a closed ring but not for an open one.
    Counting unique edges whose both endpoints are in the group is the
    correct interpretation and aligns with the patch library's
    ``edge_count`` field.
    """
    if obj is None or not vg_name:
        return 0
    vg = obj.vertex_groups.get(vg_name)
    if vg is None:
        return 0
    vg_index = vg.index
    mesh = obj.data
    vg_verts = {
        v.index for v in mesh.vertices if any(g.group == vg_index for g in v.groups)
    }
    if not vg_verts:
        return 0
    count = 0
    for edge in mesh.edges:
        v0, v1 = edge.vertices
        if v0 in vg_verts and v1 in vg_verts:
            count += 1
    return count


def get_boundary_verts(obj, vg_name: str) -> list:
    """World-space positions of every vertex in a boundary group."""
    if obj is None or not vg_name:
        return []
    vg = obj.vertex_groups.get(vg_name)
    if vg is None:
        return []
    vg_index = vg.index
    mw = obj.matrix_world
    return [
        mw @ v.co
        for v in obj.data.vertices
        if any(g.group == vg_index for g in v.groups)
    ]
