"""Unit tests for the BFS patch chain solver — runs without Blender."""

from __future__ import annotations

import pytest

from meliora_retopo import patch_solver


def _make_library() -> dict:
    """Tiny synthetic library with 4↔8, 8↔12, 12↔16 transitions + an 8-edge cap."""
    return {
        "patches/transition/4_to_8": {
            "id": "patches/transition/4_to_8",
            "category": "patches/transition",
            "inlet": {"edge_count": 4}, "outlet": {"edge_count": 8},
        },
        "patches/transition/8_to_12": {
            "id": "patches/transition/8_to_12",
            "category": "patches/transition",
            "inlet": {"edge_count": 8}, "outlet": {"edge_count": 12},
        },
        "patches/transition/12_to_16": {
            "id": "patches/transition/12_to_16",
            "category": "patches/transition",
            "inlet": {"edge_count": 12}, "outlet": {"edge_count": 16},
        },
        "patches/caps/stump_cap_8": {
            "id": "patches/caps/stump_cap_8",
            "category": "patches/caps",
            "inlet": {"edge_count": 8}, "outlet": None,
        },
    }


def test_identity_chain_empty():
    assert patch_solver.solve_patch_chain(8, 8, _make_library()) == []


def test_single_step_chain():
    chain = patch_solver.solve_patch_chain(8, 12, _make_library())
    assert chain == ["patches/transition/8_to_12"]


def test_multi_step_chain():
    chain = patch_solver.solve_patch_chain(4, 16, _make_library())
    # Expect 4→8→12→16
    assert chain is not None
    assert len(chain) == 3
    assert chain[0] == "patches/transition/4_to_8"
    assert chain[-1] == "patches/transition/12_to_16"


def test_unresolvable_chain():
    lib = _make_library()
    # No path from 20 to anything.
    assert patch_solver.solve_patch_chain(20, 8, lib) is None


def test_cap_resolution():
    chain = patch_solver.solve_patch_chain(8, None, _make_library())
    assert chain == ["patches/caps/stump_cap_8"]


def test_cap_unresolved_when_missing():
    lib = _make_library()
    del lib["patches/caps/stump_cap_8"]
    assert patch_solver.solve_patch_chain(8, None, lib) is None


def test_build_patch_graph_skips_joints():
    lib = _make_library()
    lib["patches/joints/pole_5"] = {
        "id": "patches/joints/pole_5",
        "category": "patches/joints",
        "joint": True,
        "inlet": {"edge_count": 8}, "outlet": {"edge_count": 8},
    }
    graph = patch_solver.build_patch_graph(lib)
    # The joint patch must not appear in the transition graph.
    flat = [pid for entries in graph.values() for _cnt, pid in entries]
    assert "patches/joints/pole_5" not in flat
