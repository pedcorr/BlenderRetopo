"""Run this script inside Blender (Scripting workspace) to build the
minimum-viable patch library described in spec sections 18 and 20.

It clears the current scene between patches, so save your work first.

Usage:
    1. Edit ``LIBRARY_ROOT`` below to point at your meliora_retopo/library
       directory (the addon's bundled library by default).
    2. Open Blender > Scripting > New
    3. Paste the file contents, then "Run Script".
    4. Verify each patch in the 3D viewport before continuing.

Each patch_* function:
    * builds the patch mesh with bmesh
    * tags boundary edge loops as ``BOUND_<name>`` vertex groups
    * writes ``<patch>.blend`` and ``<patch>.json`` next to it

The output schema matches ``meliora_retopo.security._PATCH_SCHEMA`` so
the addon's library loader will accept the generated descriptors
without warnings.
"""

from __future__ import annotations

import json
import math
import os

import bpy  # type: ignore
import bmesh  # type: ignore
from mathutils import Vector  # type: ignore


# ---------------------------------------------------------------------------
# Configure this for your install before running.
# ---------------------------------------------------------------------------
LIBRARY_ROOT = bpy.path.abspath("//meliora_retopo/library/")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def _add_vertex_group(obj, name: str, indices: list[int]) -> None:
    vg = obj.vertex_groups.new(name=name)
    vg.add(indices, 1.0, "REPLACE")


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _write_patch(category_subdir: str, patch_id: str, mesh_obj, descriptor: dict) -> None:
    out_dir = os.path.join(LIBRARY_ROOT, category_subdir)
    _ensure_dir(out_dir)
    blend_path = os.path.join(out_dir, f"{patch_id}.blend")
    json_path = os.path.join(out_dir, f"{patch_id}.json")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path, copy=True)
    descriptor.setdefault("category", f"patches/{category_subdir.replace(os.sep, '/').rstrip('/').split('/')[-1]}")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(descriptor, fh, indent=2)
    print(f"Wrote: {blend_path}")
    print(f"Wrote: {json_path}")


def _ring_verts(bm, n: int, z: float, radius: float = 0.5) -> list:
    return [
        bm.verts.new(
            Vector(
                (
                    math.cos(2 * math.pi * i / n) * radius,
                    math.sin(2 * math.pi * i / n) * radius,
                    z,
                )
            )
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Individual patch builders
# ---------------------------------------------------------------------------


def patch_8_to_8() -> None:
    patch_id = "8_to_8"
    _clear_scene()
    bm = bmesh.new()
    bottom = _ring_verts(bm, 8, 0.0)
    top = _ring_verts(bm, 8, 0.2)
    for i in range(8):
        nxt = (i + 1) % 8
        bm.faces.new([bottom[i], bottom[nxt], top[nxt], top[i]])
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_inlet", list(range(8)))
    _add_vertex_group(obj, "BOUND_outlet", list(range(8, 16)))
    _write_patch(
        "patches/transition", patch_id, obj,
        {
            "id": patch_id, "category": "patches/transition",
            "inlet": {"boundary": "BOUND_inlet", "edge_count": 8},
            "outlet": {"boundary": "BOUND_outlet", "edge_count": 8},
            "directional": False, "joint": False,
            "tags": ["transition", "identity"],
        },
    )


def patch_8_to_12() -> None:
    patch_id = "8_to_12"
    _clear_scene()
    bm = bmesh.new()
    bottom = _ring_verts(bm, 8, 0.0)
    middle = _ring_verts(bm, 12, 0.15)
    top = _ring_verts(bm, 12, 0.3)
    face_map = [
        (0, 1, 0, 1), (1, 2, 1, 2), (2, None, 2, 3),
        (2, 3, 3, 4), (3, 4, 4, 5), (4, None, 5, 6),
        (4, 5, 6, 7), (5, 6, 7, 8), (6, None, 8, 9),
        (6, 7, 9, 10), (7, 0, 10, 11), (0, None, 11, 0),
    ]
    for b0, b1, m0, m1 in face_map:
        if b1 is None:
            bm.faces.new([bottom[b0], middle[m0], middle[m1]])
        else:
            bm.faces.new([bottom[b0], bottom[b1], middle[m1], middle[m0]])
    for i in range(12):
        nxt = (i + 1) % 12
        bm.faces.new([middle[i], middle[nxt], top[nxt], top[i]])
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_inlet", list(range(8)))
    _add_vertex_group(obj, "BOUND_outlet", list(range(20, 32)))
    _write_patch(
        "patches/transition", patch_id, obj,
        {
            "id": patch_id, "category": "patches/transition",
            "inlet": {"boundary": "BOUND_inlet", "edge_count": 8},
            "outlet": {"boundary": "BOUND_outlet", "edge_count": 12},
            "directional": False, "joint": False,
            "tags": ["transition", "expansion"],
        },
    )


def patch_12_to_8() -> None:
    patch_id = "12_to_8"
    _clear_scene()
    bm = bmesh.new()
    bottom = _ring_verts(bm, 12, 0.0)
    middle = _ring_verts(bm, 8, 0.15)
    top = _ring_verts(bm, 8, 0.3)
    face_map = [
        (0, 1, 0, 1), (1, 2, 1, 2), (2, 3, None, 2),
        (3, 4, 2, 3), (4, 5, 3, 4), (5, 6, None, 4),
        (6, 7, 4, 5), (7, 8, 5, 6), (8, 9, None, 6),
        (9, 10, 6, 7), (10, 11, 7, 0), (11, 0, None, 0),
    ]
    for b0, b1, m0, m1 in face_map:
        if m0 is None:
            bm.faces.new([bottom[b0], bottom[b1], middle[m1]])
        else:
            bm.faces.new([bottom[b0], bottom[b1], middle[m1], middle[m0]])
    for i in range(8):
        nxt = (i + 1) % 8
        bm.faces.new([middle[i], middle[nxt], top[nxt], top[i]])
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_inlet", list(range(12)))
    _add_vertex_group(obj, "BOUND_outlet", list(range(20, 28)))
    _write_patch(
        "patches/transition", patch_id, obj,
        {
            "id": patch_id, "category": "patches/transition",
            "inlet": {"boundary": "BOUND_inlet", "edge_count": 12},
            "outlet": {"boundary": "BOUND_outlet", "edge_count": 8},
            "directional": False, "joint": False,
            "tags": ["transition", "reduction"],
        },
    )


def patch_stump_cap_8() -> None:
    patch_id = "stump_cap_8"
    _clear_scene()
    bm = bmesh.new()
    ring = _ring_verts(bm, 8, 0.0)
    inner = _ring_verts(bm, 8, 0.1, radius=0.15)
    pole = bm.verts.new(Vector((0.0, 0.0, 0.15)))
    for i in range(8):
        nxt = (i + 1) % 8
        bm.faces.new([ring[i], ring[nxt], inner[nxt], inner[i]])
    for i in range(8):
        nxt = (i + 1) % 8
        bm.faces.new([inner[i], inner[nxt], pole])
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_inlet", list(range(8)))
    _add_vertex_group(obj, "LM_pole", [16])
    _write_patch(
        "patches/caps", patch_id, obj,
        {
            "id": patch_id, "category": "patches/caps",
            "inlet": {"boundary": "BOUND_inlet", "edge_count": 8},
            "outlet": None,
            "directional": False, "joint": False,
            "tags": ["cap", "terminal"],
        },
    )


def patch_finger_tip() -> None:
    patch_id = "finger_tip"
    _clear_scene()
    bm = bmesh.new()
    ring = _ring_verts(bm, 4, 0.0, radius=0.15)
    pole = bm.verts.new(Vector((0.0, 0.0, 0.1)))
    for i in range(4):
        nxt = (i + 1) % 4
        bm.faces.new([ring[i], ring[nxt], pole])
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_inlet", list(range(4)))
    _add_vertex_group(obj, "LM_pole", [4])
    _write_patch(
        "patches/caps", patch_id, obj,
        {
            "id": patch_id, "category": "patches/caps",
            "inlet": {"boundary": "BOUND_inlet", "edge_count": 4},
            "outlet": None,
            "directional": False, "joint": False,
            "tags": ["cap", "finger", "terminal"],
        },
    )


def patch_pole_5() -> None:
    """5-way junction. Needs manual cleanup at the central pole — see spec."""
    patch_id = "pole_5"
    _clear_scene()
    bm = bmesh.new()
    def offset_ring(cx, cy, cz, r=0.3, n=8):
        return [
            bm.verts.new(
                Vector(
                    (cx + math.cos(2 * math.pi * i / n) * r,
                     cy + math.sin(2 * math.pi * i / n) * r,
                     cz)
                )
            )
            for i in range(n)
        ]
    arm = offset_ring(0.0, 0.6, 0.0)
    torso_left = offset_ring(-0.6, -0.3, 0.0)
    torso_right = offset_ring(0.6, -0.3, 0.0)
    center = bm.verts.new(Vector((0.0, 0.0, 0.0)))
    for ring in (arm, torso_left, torso_right):
        for i in range(8):
            bm.faces.new([ring[i], ring[(i + 1) % 8], center])
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_arm", list(range(8)))
    _add_vertex_group(obj, "BOUND_torso_left", list(range(8, 16)))
    _add_vertex_group(obj, "BOUND_torso_right", list(range(16, 24)))
    _add_vertex_group(obj, "LM_pole", [24])
    _write_patch(
        "patches/joints", patch_id, obj,
        {
            "id": patch_id, "category": "patches/joints",
            "inlets": [
                {"boundary": "BOUND_arm", "edge_count": 8},
                {"boundary": "BOUND_torso_left", "edge_count": 8},
                {"boundary": "BOUND_torso_right", "edge_count": 8},
            ],
            "outlets": [],
            "directional": True, "joint": True,
            "tags": ["shoulder", "hip", "junction", "5-pole"],
            "placement_hint": {"align_to": "long_axis", "normal_source": "gap_centroid"},
        },
    )
    print(f"NOTE: {patch_id} requires manual cleanup at the central pole.")


def patch_eye_loop_8() -> None:
    """Radial eye-socket patch: 8-edge outer inlet → 2 concentric rings → 8-edge inner socket opening."""
    patch_id = "eye_loop_8"
    _clear_scene()
    bm = bmesh.new()
    outer  = _ring_verts(bm, 8, 0.00, radius=0.50)
    middle = _ring_verts(bm, 8, 0.06, radius=0.32)
    inner  = _ring_verts(bm, 8, 0.10, radius=0.15)
    for i in range(8):
        nxt = (i + 1) % 8
        bm.faces.new([outer[i], outer[nxt], middle[nxt], middle[i]])
    for i in range(8):
        nxt = (i + 1) % 8
        bm.faces.new([middle[i], middle[nxt], inner[nxt], inner[i]])
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_inlet", list(range(8)))
    _add_vertex_group(obj, "BOUND_inner", list(range(16, 24)))
    _write_patch(
        os.path.join("patches", "eyes"), patch_id, obj,
        {
            "id": "patches/eyes/eye_loop_8", "category": "patches/eyes",
            "inlet":  {"boundary": "BOUND_inlet", "edge_count": 8},
            "outlet": {"boundary": "BOUND_inner", "edge_count": 8},
            "directional": False, "joint": False,
            "tags": ["eye", "socket", "radial", "facial"],
        },
    )


def patch_mouth_loop_8() -> None:
    """Radial mouth patch: 8-edge elliptical outer inlet → 2 rings → 8-edge inner lip opening."""
    patch_id = "mouth_loop_8"
    _clear_scene()
    bm = bmesh.new()
    outer_m, middle_m, inner_m = [], [], []
    for i in range(8):
        a = 2 * math.pi * i / 8
        ca, sa = math.cos(a), math.sin(a)
        outer_m .append(bm.verts.new(Vector((ca * 0.50, sa * 0.30, 0.00))))
        middle_m.append(bm.verts.new(Vector((ca * 0.32, sa * 0.20, 0.04))))
        inner_m .append(bm.verts.new(Vector((ca * 0.16, sa * 0.10, 0.07))))
    for i in range(8):
        nxt = (i + 1) % 8
        bm.faces.new([outer_m[i], outer_m[nxt], middle_m[nxt], middle_m[i]])
    for i in range(8):
        nxt = (i + 1) % 8
        bm.faces.new([middle_m[i], middle_m[nxt], inner_m[nxt], inner_m[i]])
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_inlet", list(range(8)))
    _add_vertex_group(obj, "BOUND_inner", list(range(16, 24)))
    _write_patch(
        os.path.join("patches", "mouth"), patch_id, obj,
        {
            "id": "patches/mouth/mouth_loop_8", "category": "patches/mouth",
            "inlet":  {"boundary": "BOUND_inlet", "edge_count": 8},
            "outlet": {"boundary": "BOUND_inner", "edge_count": 8},
            "directional": False, "joint": False,
            "tags": ["mouth", "lips", "radial", "facial"],
        },
    )


def patch_stump_cap_4() -> None:
    """4-edge cap for finger-tip and narrow limb-end boundaries."""
    patch_id = "stump_cap_4"
    _clear_scene()
    bm = bmesh.new()
    ring  = _ring_verts(bm, 4, 0.00, radius=0.30)
    inner = _ring_verts(bm, 4, 0.08, radius=0.10)
    pole  = bm.verts.new(Vector((0.0, 0.0, 0.12)))
    for i in range(4):
        nxt = (i + 1) % 4
        bm.faces.new([ring[i], ring[nxt], inner[nxt], inner[i]])
    for i in range(4):
        nxt = (i + 1) % 4
        bm.faces.new([inner[i], inner[nxt], pole])
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_inlet", list(range(4)))
    _add_vertex_group(obj, "LM_pole", [8])
    _write_patch(
        os.path.join("patches", "caps"), patch_id, obj,
        {
            "id": patch_id, "category": "patches/caps",
            "inlet": {"boundary": "BOUND_inlet", "edge_count": 4},
            "outlet": None,
            "directional": False, "joint": False,
            "tags": ["cap", "finger", "terminal"],
        },
    )


def patch_flat_grid() -> None:
    patch_id = "flat_grid"
    _clear_scene()
    bm = bmesh.new()
    rows, cols = 5, 5
    verts = [
        [bm.verts.new(Vector((c * 0.25, r * 0.25, 0.0))) for c in range(cols)]
        for r in range(rows)
    ]
    for r in range(rows - 1):
        for c in range(cols - 1):
            bm.faces.new(
                [verts[r][c], verts[r][c + 1], verts[r + 1][c + 1], verts[r + 1][c]]
            )
    mesh = bpy.data.meshes.new(patch_id)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(patch_id, mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    _add_vertex_group(obj, "BOUND_bottom", [verts[0][c].index for c in range(cols)])
    _add_vertex_group(obj, "BOUND_top", [verts[rows - 1][c].index for c in range(cols)])
    _add_vertex_group(obj, "BOUND_left", [verts[r][0].index for r in range(rows)])
    _add_vertex_group(obj, "BOUND_right", [verts[r][cols - 1].index for r in range(rows)])
    _write_patch(
        "patches/surface", patch_id, obj,
        {
            "id": patch_id, "category": "patches/surface",
            "boundaries": {
                "bottom": {"boundary": "BOUND_bottom", "edge_count": 4},
                "top": {"boundary": "BOUND_top", "edge_count": 4},
                "left": {"boundary": "BOUND_left", "edge_count": 4},
                "right": {"boundary": "BOUND_right", "edge_count": 4},
            },
            "directional": False, "joint": False,
            "tags": ["surface", "flat", "panel", "hard_surface"],
        },
    )


# ---------------------------------------------------------------------------
# Run-all entry point
# ---------------------------------------------------------------------------


PATCHES = (
    patch_8_to_8,
    patch_8_to_12,
    patch_12_to_8,
    patch_stump_cap_8,
    patch_stump_cap_4,
    patch_finger_tip,
    patch_pole_5,
    patch_eye_loop_8,
    patch_mouth_loop_8,
    patch_flat_grid,
)


def build_all() -> None:
    print(f"Output dir: {LIBRARY_ROOT}")
    for fn in PATCHES:
        print(f"--- {fn.__name__} ---")
        fn()
    print("--- done. ---")


if __name__ == "__main__":
    build_all()
