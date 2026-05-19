"""Unit tests for semantic_detector — runs without Blender.

All tests use a minimal mock sculpt object that exposes the same
.data.vertices, .data.polygons, and .matrix_world attributes accessed
by semantic_detector.  No mathutils or bpy is required.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from meliora_retopo import semantic_detector as sd


# ---------------------------------------------------------------------------
# Mock objects
# ---------------------------------------------------------------------------

class _V:
    """Mock Blender vertex."""
    def __init__(self, co, normal=(0.0, 0.0, 1.0)):
        self.co     = tuple(co)
        self.normal = tuple(normal)


class _P:
    """Mock Blender polygon (triangle)."""
    def __init__(self, vids):
        self.vertices = list(vids)


class _Mesh:
    def __init__(self, verts, polys=None):
        self.vertices = [_V(v) for v in verts]
        self.polygons = polys or []


class _Obj:
    """Mock Blender object with identity transform."""
    def __init__(self, verts, polys=None):
        self.data          = _Mesh(verts, polys)
        self.matrix_world  = np.eye(4)  # identity — world == local


def _capsule(n_rings: int = 30, n_circ: int = 12, height: float = 4.0) -> list[tuple]:
    """Generate a capsule-like point cloud (body + two hemispherical caps)."""
    pts = []
    for r in range(n_rings):
        y = -height / 2 + height * r / (n_rings - 1)
        bulge_factor = 1.0 - 0.5 * max(0, abs(y) / (height / 2) - 0.7)
        radius = 0.5 * bulge_factor
        for c in range(n_circ):
            angle = 2 * math.pi * c / n_circ
            pts.append((radius * math.cos(angle), y, radius * math.sin(angle)))
    return pts


def _dumbbell(n_rings: int = 50, n_circ: int = 12, height: float = 6.0) -> list[tuple]:
    """Two wide bulbs connected by a narrow neck.

    The radius ratio of neck:bulb is ~0.20/0.80 = 0.25, well below
    NECK_RATIO=0.78, so the bottleneck detector should always fire here.
    """
    pts = []
    for r in range(n_rings):
        t   = r / (n_rings - 1)
        y   = (t - 0.5) * height
        abs_t = abs(t - 0.5)         # 0 at center, 0.5 at ends
        if abs_t < 0.12:
            radius = 0.20            # narrow neck at center
        elif abs_t > 0.30:
            radius = 0.80            # wide bulbs at the ends
        else:
            # smooth ramp
            frac = (abs_t - 0.12) / 0.18
            radius = 0.20 + (0.80 - 0.20) * frac
        for c in range(n_circ):
            angle = 2 * math.pi * c / n_circ
            pts.append((radius * math.cos(angle), y, radius * math.sin(angle)))
    return pts


def _uniform_sphere(n: int = 200, radius: float = 1.0) -> list[tuple]:
    """Fibonacci sphere points — no bottleneck topology."""
    pts = []
    golden = (1 + math.sqrt(5)) / 2
    for i in range(n):
        theta = 2 * math.pi * i / golden
        phi   = math.acos(1 - 2 * (i + 0.5) / n)
        pts.append((
            radius * math.sin(phi) * math.cos(theta),
            radius * math.cos(phi),
            radius * math.sin(phi) * math.sin(theta),
        ))
    return pts


# ---------------------------------------------------------------------------
# Primary-axis helper
# ---------------------------------------------------------------------------

def test_primary_axis_cylinder():
    """For a cylinder aligned to Y the primary axis should be near (0,1,0)."""
    pts = _capsule(n_rings=20, n_circ=8, height=4.0)
    verts = np.array(pts, dtype=np.float64)
    primary, p_min, p_max = sd._primary_axis(verts)
    # Largest extent is Y
    assert abs(primary[1]) > 0.9, f"Expected Y-dominant axis, got {primary}"
    assert p_max - p_min > 3.0


def test_primary_axis_sphere():
    """For a sphere all extents are equal; axis is arbitrary but normalised."""
    pts = _uniform_sphere(200)
    verts = np.array(pts, dtype=np.float64)
    primary, p_min, p_max = sd._primary_axis(verts)
    assert abs(np.linalg.norm(primary) - 1.0) < 1e-6
    assert p_max > p_min


# ---------------------------------------------------------------------------
# Joint plane detection
# ---------------------------------------------------------------------------

def test_no_joints_on_tiny_mesh():
    """Fewer than 12 verts → empty result."""
    obj = _Obj([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    zones = sd._detect_joint_planes(obj)
    assert zones == []


def test_joints_detected_on_dumbbell():
    """A dumbbell with a 4:1 bulb:neck ratio should produce at least one zone."""
    pts = _dumbbell(n_rings=50, n_circ=16, height=6.0)
    obj = _Obj(pts)
    zones = sd._detect_joint_planes(obj)
    assert len(zones) >= 1, "Expected at least one bottleneck zone on dumbbell"


def test_zone_types_are_valid():
    """Every zone must have a recognised type and a non-zero normal."""
    pts = _dumbbell(n_rings=50, n_circ=16, height=6.0)
    obj = _Obj(pts)
    zones = sd._detect_joint_planes(obj)
    valid = {"joint", "eye_socket", "mouth", "limb_cap"}
    for z in zones:
        assert z.zone_type in valid, f"Unexpected zone_type: {z.zone_type}"
        assert np.linalg.norm(z.normal) > 0.9, "Normal must be a unit vector"
        assert z.radius > 0


def test_joint_labels_are_strings():
    """Labels must be non-empty strings."""
    pts = _dumbbell(n_rings=40, n_circ=10, height=4.0)
    obj = _Obj(pts)
    for z in sd._detect_joint_planes(obj):
        assert isinstance(z.label, str) and z.label


def test_matrix_world_offset_applied():
    """Zones on a dumbbell translated by (10,0,0) should be near X=10."""
    pts = _dumbbell(n_rings=50, n_circ=12, height=6.0)
    obj = _Obj(pts)
    # Align dumbbell to X axis and translate to X=10
    M = np.eye(4)
    # Rotate so Y→X by swapping columns 0 and 1 of the rotation part
    M[0, 0] = 0.0; M[0, 1] = 1.0
    M[1, 0] = 1.0; M[1, 1] = 0.0
    M[0, 3] = 10.0  # translate X
    obj.matrix_world = M
    zones = sd._detect_joint_planes(obj)
    if zones:
        for z in zones:
            # Center should be in the vicinity of X=10 after translation
            assert z.center[0] > 8.0, f"Zone center X={z.center[0]} not near 10"


# ---------------------------------------------------------------------------
# Concavity detection
# ---------------------------------------------------------------------------

def test_concavity_skipped_below_min_verts():
    """Meshes below SEMANTIC_CONCAVITY_MIN_VERTS get no concavity zones."""
    from meliora_retopo import constants
    small_pts = [(i * 0.01, 0, 0) for i in range(constants.SEMANTIC_CONCAVITY_MIN_VERTS - 1)]
    obj = _Obj(small_pts)
    zones = sd._detect_concavity_zones(obj)
    assert zones == []


def test_concavity_all_flat_normals():
    """All-flat normals (same direction) → curvature is zero → no clusters."""
    pts = [(float(i), float(j), 0.0) for i in range(50) for j in range(50)]
    polys = []
    for i in range(49):
        for j in range(49):
            a = i * 50 + j
            polys.append(_P([a, a + 1, a + 51, a + 50]))
    obj = _Obj(pts, polys)
    # Force flat normals
    for v in obj.data.vertices:
        v = type(v)(v.co, normal=(0.0, 0.0, 1.0))
    zones = sd._detect_concavity_zones(obj)
    # Flat mesh → no deeply concave verts → 0 zones
    assert len(zones) == 0


# ---------------------------------------------------------------------------
# Full detect_semantic_zones integration
# ---------------------------------------------------------------------------

def test_detect_semantic_zones_returns_list():
    pts = _dumbbell(n_rings=40, n_circ=12, height=4.0)
    obj = _Obj(pts)
    zones = sd.detect_semantic_zones(obj)
    assert isinstance(zones, list)
    for z in zones:
        assert isinstance(z, sd.SemanticZone)


def test_detect_semantic_zones_no_crash_on_sphere():
    """Even a sphere (no bottleneck) should not raise."""
    pts = _uniform_sphere(300)
    obj = _Obj(pts)
    zones = sd.detect_semantic_zones(obj)
    assert isinstance(zones, list)
