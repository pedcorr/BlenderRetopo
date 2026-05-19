"""Step 12 — BFS patch chain solver with local cross-field orientation.

For every open seam, find the shortest chain of patches whose edge
counts step from ``edge_count_a`` to ``edge_count_b`` through the
patch library's transition graph. Caps are handled separately by
looking for a category ``patches/caps`` entry whose inlet matches
``edge_count_a``.

The cross-field direction for each filled seam is computed by
sampling boundary edge directions from both adjacent placed templates
and passing them through ``field.local_cross_field``. Below
``FIELD_MIN_CONSTRAINTS`` we fall back to ``None`` — the placer then
uses bounding-box orientation. Silent failure is forbidden by the
spec, so the fallback is logged.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

from . import constants
from .field import extract_boundary_edge_directions, local_cross_field
from .library import iter_library_entries
from .logging_setup import get_logger
from .seam import Seam, SeamGraph, SeamState

_log = get_logger("patch_solver")


def build_patch_graph(library: dict) -> dict[int, list[tuple[int, str]]]:
    """Adjacency list of edge-count → [(neighbor_count, patch_id)]."""
    graph: dict[int, list[tuple[int, str]]] = {}
    for tid, desc in iter_library_entries(library):
        if "patches" not in desc.get("category", ""):
            continue
        if desc.get("joint"):
            continue
        inlet = desc.get("inlet") or {}
        outlet = desc.get("outlet") or {}
        ca = inlet.get("edge_count")
        cb = outlet.get("edge_count")
        if isinstance(ca, int) and isinstance(cb, int):
            graph.setdefault(ca, []).append((cb, tid))
            graph.setdefault(cb, []).append((ca, tid))
    return graph


def solve_patch_chain(count_a: int, count_b: Optional[int], library: dict) -> Optional[list[str]]:
    """Return a patch chain from ``count_a`` → ``count_b`` or None."""
    if count_b is None:
        for tid, desc in iter_library_entries(library):
            if not desc.get("category", "").startswith("patches/caps"):
                continue
            inlet = desc.get("inlet") or {}
            if inlet.get("edge_count") == count_a:
                return [tid]
        return None

    if count_a == count_b:
        return []

    graph = build_patch_graph(library)
    queue: deque = deque([(count_a, [])])
    visited = {count_a}
    max_chain_length = 8  # safety cap — anything past this is library/pathing error.
    while queue:
        current, path = queue.popleft()
        if len(path) > max_chain_length:
            continue
        for neighbor, pid in graph.get(current, []):
            new_path = path + [pid]
            if neighbor == count_b:
                return new_path
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, new_path))
    return None


def compute_seam_orientation(seam: Seam, graph: SeamGraph, library: dict):
    """Compute dominant flow direction using boundary edges as constraints."""
    if not seam.gap_samples:
        return None

    constraints: list = []
    obj_a = graph.nodes.get(seam.node_a)
    if obj_a is not None and seam.boundary_a:
        constraints += extract_boundary_edge_directions(obj_a, seam.boundary_a)
    if seam.node_b:
        obj_b = graph.nodes.get(seam.node_b)
        if obj_b is not None and seam.boundary_b:
            constraints += extract_boundary_edge_directions(obj_b, seam.boundary_b)

    if len(constraints) < constants.FIELD_MIN_CONSTRAINTS:
        _log.info(
            "Seam '%s' has %d field constraints (< %d); falling back to bbox orientation.",
            seam.seam_id,
            len(constraints),
            constants.FIELD_MIN_CONSTRAINTS,
        )
        return None

    return local_cross_field(seam.gap_samples, constraints)


def solve_all_seams(graph: SeamGraph, library: dict) -> SeamGraph:
    """Resolve every open seam and tag its state."""
    resolved = 0
    unresolved = 0
    for seam in graph.seams:
        if seam.state.value != "open":
            continue
        chain = solve_patch_chain(seam.edge_count_a, seam.edge_count_b, library)
        if chain is None:
            seam.state = SeamState.UNRESOLVABLE
            seam.note = (
                f"No patch chain from {seam.edge_count_a} to "
                f"{seam.edge_count_b} found in the library."
            )
            _log.warning("Seam '%s' unresolvable: %s", seam.seam_id, seam.note)
            unresolved += 1
        else:
            seam.patch_chain = chain
            seam.flow_direction = compute_seam_orientation(seam, graph, library)
            seam.state = SeamState.FILLED
            resolved += 1
    _log.info("Seam solve: %d filled, %d unresolvable.", resolved, unresolved)
    return graph
