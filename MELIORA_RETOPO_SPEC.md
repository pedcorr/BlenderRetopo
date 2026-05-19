# Meliora Retopo — Claude Code Implementation Spec
**Version:** 2.0  
**Target:** Blender Python Addon (bpy)  
**Blender Version:** 4.x+  
**Python:** 3.11+ (Blender bundled)  
**Dependencies:** numpy (bundled), mathutils (bundled), json, os, math

---

## Overview

Meliora Retopo is a semantic-aware, library-driven automatic retopology addon for Blender. It operates as a **hybrid system** combining two complementary layers:

- **Template Layer** — defines *what* the topology is: anatomical structure, pole placement, joint configuration, edge loop count. Sourced from a curated library of `.blend` files with correct topology per domain.
- **Field Layer** — defines *which direction* the topology flows: loop rotation along curved spines, patch orientation in gap regions, curvature-aligned grid direction on open surfaces, sharp-edge-constrained flow on hard surface.

Neither layer alone produces correct results. Templates without field orientation produce correct structure but wrong flow on posed or twisted geometry. Field algorithms without templates produce even quads but wrong structure — no correct poles, no anatomically valid loops. Together they solve what no existing tool solves: **correct topology structure with correct topology flow for any posed, organic, or hard surface mesh**.

The pipeline takes a high-density sculpt with named vertex groups and produces a clean animation-ready low-poly mesh with minimal artist intervention.

---

## Architecture at a Glance

```
SCULPT (high density, named vertex groups)
  │
  ├─[1]  NORMALIZE      Correct outward face normals
  ├─[2]  SAMPLE         FaceSample per face: position, normal, thickness
  ├─[3]  COVERAGE       Fibonacci sphere scan + blind spot resolution
  ├─[4]  CLASSIFY       Primitive type, topology intent, hard surface flag
  │       └─ Field:     Principal curvature direction
  │          Field:     Sharp edge flow constraints (hard surface only)
  ├─[5]  MEDIAL         Curved spine + bend points per part
  │       └─ Field:     Parallel transport frames for loop rotation
  ├─[6]  MANIFEST       Name match → geometry match → primitive fallback
  ├─[7]  LIBRARY QUERY  Template selection per part
  ├─[8]  DEFORM         Template placement + curve deform along medial axis
  │       └─ Field:     Transport frame rotation applied per cross-section slice
  ├─[9]  SEAM GRAPH     Boundary analysis, gap detection, open end tagging
  ├─[10] PATCH SOLVE    BFS chain solver per seam
  │       └─ Field:     Local cross-field orients each patch before placement
  ├─[11] FINALIZE       Join + system Shrinkwrap + merge by distance
  └─[12] REVIEW         Artist panel — overrides, re-runs, manual patches

CLEAN RETOPO MESH
```

---

## Project Structure

```
meliora_retopo/
  __init__.py                  ← addon registration + PropertyGroup
  constants.py                 ← all thresholds, enums, defaults
  normalize.py                 ← normal correction + transform apply
  sampler.py                   ← FaceSample extraction from face normals + raycast
  coverage.py                  ← Fibonacci sphere scanner + blind spot resolver
  field.py                     ← ALL field computations (new module)
  classifier.py                ← primitive shape classifier (imports field.py)
  medial.py                    ← medial axis + bend points (imports field.py)
  manifest.py                  ← part manifest builder
  library.py                   ← library loader + query engine
  deformer.py                  ← template placement + deformation (imports field.py)
  seam.py                      ← seam graph builder (imports field.py)
  patch_solver.py              ← BFS patch chain solver (imports field.py)
  stitcher.py                  ← join + shrinkwrap + merge
  ui/
    panel.py                   ← N-panel layout
    overlays.py                ← viewport confidence color overlays
    operators.py               ← all bpy.types.Operator subclasses
  library/
    humanoid/
      arm_upper.json + .blend
      arm_lower.json + .blend
      hand_open.json + .blend
      hand_grip.json + .blend
      head.json + .blend
      torso.json + .blend
      leg_upper.json + .blend
      leg_lower.json + .blend
      foot.json + .blend
    animals/
      quadruped_body.json + .blend
      quadruped_leg.json + .blend
      quadruped_head.json + .blend
    primitives/
      cylinder_simple.json + .blend
      sphere_simple.json + .blend
      box_simple.json + .blend
      cone_simple.json + .blend
      capsule_simple.json + .blend
      torus_simple.json + .blend
    hard_surface/
      mechanical/
        cylinder_mechanical.json + .blend
        hinge.json + .blend
      panels/
        flat_panel.json + .blend
        curved_panel.json + .blend
      weapons/
        barrel.json + .blend
        stock.json + .blend
        magazine_box.json + .blend
    patches/
      transition/
        4_to_8.json + .blend
        8_to_4.json + .blend
        6_to_8.json + .blend
        8_to_6.json + .blend
        8_to_8.json + .blend
        8_to_12.json + .blend
        12_to_8.json + .blend
      joints/
        pole_3.json + .blend
        pole_5.json + .blend
        elbow_bend.json + .blend
        knee_bend.json + .blend
      caps/
        stump_cap_4.json + .blend
        stump_cap_8.json + .blend
        stump_cap_12.json + .blend
        finger_tip.json + .blend
      surface/
        flat_grid.json + .blend
        convex_wrap.json + .blend
      hard_surface/
        panel_line.json + .blend
        inset_square.json + .blend
        corner_support.json + .blend
```

---

## 1. Addon Registration — `__init__.py`

```python
bl_info = {
    "name":        "Meliora Retopo",
    "author":      "Meliora Group",
    "version":     (2, 0, 0),
    "blender":     (4, 0, 0),
    "location":    "View3D > N-Panel > Meliora Retopo",
    "description": "Hybrid semantic+field automatic retopology from sculpts",
    "category":    "Mesh",
}
```

### Scene Properties

```python
class MelioraRetopProperties(bpy.types.PropertyGroup):
    sculpt_object:           PointerProperty(type=bpy.types.Object)
    library_path:            StringProperty(default="//meliora_retopo/library/")
    confidence_threshold:    FloatProperty(default=20.0, min=0.0, max=100.0)
    raycast_positions:       IntProperty(default=26, min=8, max=128)
    shrinkwrap_offset:       FloatProperty(default=0.001)
    merge_distance:          FloatProperty(default=0.001)
    medial_slices:           IntProperty(default=20, min=8, max=64)
    show_overlays:           BoolProperty(default=True)
    use_field_orientation:   BoolProperty(default=True)
    field_weight:            FloatProperty(default=1.0, min=0.0, max=1.0)
```

Serialize all pipeline intermediate results to `bpy.context.scene["meliora_pipeline_data"]` as JSON so the pipeline can be paused and resumed between steps without recomputing.

---

## 2. Normal Correction — `normalize.py`

Run as the absolute first step. Every downstream operation depends on correct outward normals.

```python
def ensure_correct_normals(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')

def apply_transform(obj: bpy.types.Object) -> None:
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
```

---

## 3. Face Normal Sampler — `sampler.py`

### Data Structure

```python
@dataclass
class FaceSample:
    face_index:  int
    position:    Vector      # world space face center
    normal:      Vector      # world space outward face normal
    thickness:   float|None  # inward raycast distance; None if open mesh
    part_name:   str|None    # vertex group name; assigned after sampling
    occluded:    bool        # True if no scanner could see this face
```

### Primary Sampling

The mesh is its own sensor array. One FaceSample per face — extracted directly from face normals. No guessing, no uneven distribution. Scales naturally with mesh density: denser sculpt = more samples where the surface is more complex.

```python
def sample_from_face_normals(obj: bpy.types.Object) -> list[FaceSample]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(obj, depsgraph)
    mesh = obj.data
    mw   = obj.matrix_world
    mw3  = mw.to_3x3().normalized()
    samples = []

    for face in mesh.polygons:
        center    = mw @ face.center
        normal    = (mw3 @ face.normal).normalized()
        hit,_,_,_ = bvh.ray_cast(center + normal * 0.001, -normal, 100.0)
        thickness = (Vector(hit) - center).length if hit else None
        samples.append(FaceSample(
            face_index = face.index,
            position   = center,
            normal     = normal,
            thickness  = thickness,
            part_name  = None,
            occluded   = False,
        ))
    return samples

def assign_parts_to_samples(obj: bpy.types.Object,
                            samples: list[FaceSample]) -> None:
    mesh = obj.data
    vert_groups = {}
    for v in mesh.vertices:
        for g in v.groups:
            vert_groups.setdefault(v.index, []).append(
                obj.vertex_groups[g.group].name)
    for sample in samples:
        face  = mesh.polygons[sample.face_index]
        votes = {}
        for vi in face.vertices:
            for gname in vert_groups.get(vi, []):
                votes[gname] = votes.get(gname, 0) + 1
        if votes:
            sample.part_name = max(votes, key=votes.get)
```

---

## 4. Coverage Algorithm — `coverage.py`

### Fibonacci Sphere Scanner

```python
def fibonacci_sphere_positions(obj: bpy.types.Object,
                               n: int = 26) -> list[Vector]:
    import math
    golden = (1 + 5**0.5) / 2
    radius = max(obj.dimensions) * 1.5
    center = obj.location
    positions = []
    for i in range(n):
        theta = 2 * math.pi * i / golden
        phi   = math.acos(1 - 2 * (i + 0.5) / n)
        x = math.sin(phi) * math.cos(theta)
        y = math.sin(phi) * math.sin(theta)
        z = math.cos(phi)
        positions.append(center + Vector((x, y, z)) * radius)
    return positions
```

### Coverage Verification

```python
def verify_coverage(obj: bpy.types.Object,
                    samples: list[FaceSample],
                    scanner_positions: list[Vector]) -> set[int]:
    uncovered = set(s.face_index for s in samples)
    for scan_pos in scanner_positions:
        for sample in samples:
            to_scanner = (scan_pos - sample.position).normalized()
            if sample.normal.dot(to_scanner) > 0.1:
                uncovered.discard(sample.face_index)
    for sample in samples:
        if sample.face_index in uncovered:
            sample.occluded = True
    return uncovered
```

### Blind Spot Resolution

```python
def resolve_blind_spots(obj: bpy.types.Object,
                        uncovered_faces: set[int],
                        existing_positions: list[Vector]) -> list[Vector]:
    mesh   = obj.data
    mw     = obj.matrix_world
    mw3    = mw.to_3x3().normalized()
    radius = max(obj.dimensions) * 1.5
    additional = []
    for face_idx in uncovered_faces:
        face   = mesh.polygons[face_idx]
        normal = (mw3 @ face.normal).normalized()
        center = mw @ face.center
        pos    = center + normal * radius
        if all((pos - p).length > radius * 0.2
               for p in existing_positions + additional):
            additional.append(pos)
    return additional

def run_coverage_pass(obj: bpy.types.Object,
                      samples: list[FaceSample],
                      base_count: int = 26) -> list[Vector]:
    positions  = fibonacci_sphere_positions(obj, base_count)
    uncovered  = verify_coverage(obj, samples, positions)
    additional = resolve_blind_spots(obj, uncovered, positions)
    return positions + additional
```

---

## 5. Field Computations — `field.py`

This is the core new module in v2. It contains all field algorithm functions. All computations are **local** — no global mesh solve. Each function operates only on the region passed to it, keeping performance predictable and allowing the pipeline to process parts independently.

The four field functions solve four distinct problems that the template layer alone cannot handle:

| Function | Problem Solved |
|---|---|
| `parallel_transport_frames` | Loop rotation on twisted/curved limbs |
| `local_cross_field` | Patch orientation in gap regions |
| `principal_curvature_direction` | Grid alignment on open organic surfaces |
| `sharp_edge_flow_directions` | Topology flow constraint near hard edges |

### 5a. Parallel Transport Frames

Propagates an orientation frame along a curved medial axis without artificial twist accumulation. Each frame gives the correct rotational orientation for the cross-section ring at that point along the spine.

Without this: a twisted forearm gets loops at the wrong rotation angle — structurally correct but visually wrong and deforming badly.
With this: every cross-section slice gets its correct orientation regardless of how much the limb curves or twists through space.

```python
def parallel_transport_frames(
    medial_axis: list[Vector],
    initial_normal: Vector
) -> list[tuple[Vector, Vector, Vector, Vector]]:
    """
    Returns list of (position, tangent, normal, binormal) per medial axis point.
    Orientation propagates smoothly along the curve with no twist accumulation.
    """
    import mathutils

    if len(medial_axis) < 2:
        return []

    frames  = []
    tangent = (medial_axis[1] - medial_axis[0]).normalized()
    normal  = initial_normal - initial_normal.dot(tangent) * tangent
    if normal.length < 1e-6:
        normal = tangent.orthogonal()
    normal  = normal.normalized()

    for i in range(len(medial_axis) - 1):
        binormal = tangent.cross(normal).normalized()
        frames.append((medial_axis[i], tangent.copy(),
                       normal.copy(), binormal.copy()))

        next_tangent = (medial_axis[i+2] - medial_axis[i+1]).normalized() \
                       if i + 1 < len(medial_axis) - 1 else tangent

        axis = tangent.cross(next_tangent)
        if axis.length > 1e-6:
            angle  = tangent.angle(next_tangent)
            q      = mathutils.Quaternion(axis.normalized(), angle)
            normal = q @ normal
        tangent = next_tangent

    frames.append((medial_axis[-1], tangent, normal,
                   tangent.cross(normal).normalized()))
    return frames
```

### 5b. Local Cross-Field for Patch Orientation

Interpolates the dominant topology flow direction across a gap region using boundary edge directions from adjacent templates as constraints. Orients each patch correctly before placement so Shrinkwrap only handles surface projection, not rotation correction.

Without this: patches placed in diagonal or curved gaps are frequently misaligned — Shrinkwrap cannot rotate them.
With this: each patch is pre-rotated to the correct flow direction before Shrinkwrap runs.

```python
def local_cross_field(
    gap_samples: list,
    boundary_constraints: list[tuple[Vector, Vector]]
) -> Vector:
    """
    gap_samples: FaceSamples in the gap region.
    boundary_constraints: (world_position, edge_direction) pairs from
        the boundary edge loops of adjacent placed templates.
    Returns dominant flow direction for patch grid pre-rotation.
    """
    if not boundary_constraints:
        return Vector((0, 0, 1))

    weighted_dirs = []
    for sample in gap_samples:
        weight_sum = 0.0
        dir_sum    = Vector((0, 0, 0))
        for pos, direction in boundary_constraints:
            dist   = (sample.position - pos).length
            weight = 1.0 / (dist * dist + 1e-6)
            dir_sum    += direction * weight
            weight_sum += weight
        if weight_sum > 0:
            weighted_dirs.append(dir_sum / weight_sum)

    if not weighted_dirs:
        return Vector((0, 0, 1))
    avg = sum(weighted_dirs, Vector((0, 0, 0))) / len(weighted_dirs)
    return avg.normalized() if avg.length > 1e-6 else Vector((0, 0, 1))


def extract_boundary_edge_directions(
    obj: bpy.types.Object,
    vg_name: str
) -> list[tuple[Vector, Vector]]:
    """
    Returns (midpoint, direction) for each edge in a boundary vertex group.
    Feeds into local_cross_field as boundary_constraints.
    """
    vg = obj.vertex_groups.get(vg_name)
    if not vg:
        return []
    mw   = obj.matrix_world
    mesh = obj.data
    vg_verts = {v.index for v in mesh.vertices
                if any(g.group == vg.index for g in v.groups)}
    constraints = []
    for edge in mesh.edges:
        v0, v1 = edge.vertices
        if v0 in vg_verts and v1 in vg_verts:
            p0  = mw @ mesh.vertices[v0].co
            p1  = mw @ mesh.vertices[v1].co
            constraints.append(((p0 + p1) / 2, (p1 - p0).normalized()))
    return constraints
```

### 5c. Principal Curvature Direction

Estimates the dominant surface flow direction from face normal variance across a region. The direction of **least** normal variance is the direction topology should flow along. The direction of **greatest** normal variance is where loops should concentrate (cross-loops).

This is the local equivalent of what ZRemesher's cross-field computes globally — applied here only to the patch region needing orientation, not to the whole mesh.

```python
def principal_curvature_direction(samples: list) -> Vector:
    """
    Returns direction of least normal variance = natural surface flow.
    Use as primary grid axis for surface patch orientation.
    """
    import numpy as np
    if len(samples) < 3:
        return Vector((0, 1, 0))
    normals  = np.array([[s.normal.x, s.normal.y, s.normal.z] for s in samples])
    centered = normals - normals.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    return Vector(vh[-1]).normalized()  # last row = min variance


def secondary_curvature_direction(samples: list) -> Vector:
    """
    Returns direction of greatest normal variance = cross-loop axis.
    """
    import numpy as np
    if len(samples) < 3:
        return Vector((1, 0, 0))
    normals  = np.array([[s.normal.x, s.normal.y, s.normal.z] for s in samples])
    centered = normals - normals.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    return Vector(vh[0]).normalized()  # first row = max variance
```

### 5d. Sharp Edge Flow Constraints

Detects sharp edges on a hard surface mesh and returns their direction vectors as topology constraints. Topology must flow parallel to sharp edges on both sides — this is the rule that makes hard surface retopology look correct.

```python
def sharp_edge_flow_directions(
    obj: bpy.types.Object,
    angle_threshold: float = 1.2   # ~70 degrees
) -> list[tuple[Vector, Vector]]:
    """
    Returns (midpoint, edge_direction) for every sharp edge.
    Feeds into local_cross_field as hard constraints near panel lines.
    """
    mesh = obj.data
    mw   = obj.matrix_world
    mw3  = mw.to_3x3().normalized()

    edge_faces: dict[int, list] = {}
    for face in mesh.polygons:
        for ek in face.edge_keys:
            edge_faces.setdefault(hash(ek), []).append(face)

    constraints = []
    for edge in mesh.edges:
        faces = edge_faces.get(hash(edge.key), [])
        if len(faces) == 2:
            n1 = (mw3 @ faces[0].normal).normalized()
            n2 = (mw3 @ faces[1].normal).normalized()
            if n1.angle(n2) > angle_threshold:
                p0 = mw @ mesh.vertices[edge.vertices[0]].co
                p1 = mw @ mesh.vertices[edge.vertices[1]].co
                constraints.append(((p0 + p1) / 2, (p1 - p0).normalized()))
    return constraints


def is_hard_surface(curvature_variance: float,
                    thickness_variance: float) -> bool:
    return curvature_variance < 0.05 and thickness_variance < 0.05
```

---

## 6. Shape Classifier — `classifier.py`

### Per-Part Statistics

```python
@dataclass
class PartStats:
    part_name:               str
    samples:                 list
    centroid:                Vector
    dimensions:              tuple[float, float, float]
    length_to_width:         float
    taper_ratio:             float
    cross_section_roundness: float
    curvature_variance:      float
    thickness_variance:      float
    long_axis:               Vector
    mid_axis:                Vector
    short_axis:              Vector
    primitive_type:          str
    topology_intent:         str    # "organic"|"mechanical"|"static"|"subd"
    pose_confidence:         str    # "high"|"medium"|"low"
    hard_surface:            bool
    flow_direction:          Vector
    cross_direction:         Vector
    sharp_constraints:       list
```

### Compute Part Statistics

```python
def compute_part_stats(part_name: str, samples: list) -> PartStats:
    import numpy as np
    from field import (principal_curvature_direction,
                       secondary_curvature_direction,
                       is_hard_surface)

    positions = np.array([[s.position.x, s.position.y, s.position.z]
                          for s in samples])
    normals   = np.array([[s.normal.x, s.normal.y, s.normal.z]
                          for s in samples])
    centroid  = positions.mean(axis=0)
    centered  = positions - centroid

    _, eigenvalues, vh = np.linalg.svd(centered, full_matrices=False)

    ratio = eigenvalues[0] / (eigenvalues[1] + 1e-6)
    if ratio > 3.0:   pose_confidence = "high"
    elif ratio > 1.5: pose_confidence = "medium"
    else:             pose_confidence = "low"

    proj = [centered.dot(vh[i]) for i in range(3)]
    dims = tuple(sorted([p.max() - p.min() for p in proj], reverse=True))
    length_to_width = dims[0] / (dims[1] + 1e-6)

    q1 = positions[proj[0] < np.percentile(proj[0], 25)]
    q3 = positions[proj[0] > np.percentile(proj[0], 75)]
    taper = 0.0
    if len(q1) > 0 and len(q3) > 0:
        s1 = np.std(q1 - q1.mean(axis=0))
        s3 = np.std(q3 - q3.mean(axis=0))
        taper = abs(s1 - s3) / (max(s1, s3) + 1e-6)

    mid_mask  = ((proj[0] > np.percentile(proj[0], 40)) &
                 (proj[0] < np.percentile(proj[0], 60)))
    mid_pts   = centered[mid_mask]
    roundness = 0.5
    if len(mid_pts) > 0:
        dists     = np.sqrt(mid_pts.dot(vh[1])**2 + mid_pts.dot(vh[2])**2)
        roundness = float(np.clip(1 - np.std(dists)/(np.mean(dists)+1e-6), 0, 1))

    cv = float(np.linalg.norm(normals - normals.mean(axis=0), axis=1).mean())
    tv = float(np.std([s.thickness for s in samples if s.thickness is not None])
               if any(s.thickness for s in samples) else 0.0)

    hard   = is_hard_surface(cv, tv)
    intent = ("mechanical" if hard and length_to_width > 2.0
              else "static" if hard
              else "organic")

    flow  = principal_curvature_direction(samples)
    cross = secondary_curvature_direction(samples)

    stats = PartStats(
        part_name=part_name, samples=samples,
        centroid=Vector(centroid), dimensions=dims,
        length_to_width=float(length_to_width), taper_ratio=float(taper),
        cross_section_roundness=roundness, curvature_variance=cv,
        thickness_variance=tv,
        long_axis=Vector(vh[0]), mid_axis=Vector(vh[1]), short_axis=Vector(vh[2]),
        primitive_type="", topology_intent=intent,
        pose_confidence=pose_confidence, hard_surface=hard,
        flow_direction=flow, cross_direction=cross, sharp_constraints=[],
    )
    stats.primitive_type = classify_primitive(stats)
    return stats
```

### Primitive Classifier

```python
def classify_primitive(stats: PartStats) -> str:
    r, ro, t, tv = (stats.length_to_width, stats.cross_section_roundness,
                    stats.taper_ratio,     stats.thickness_variance)
    if r > 2.5 and ro > 0.65 and t < 0.3: return "cylinder"
    if r > 2.0 and t > 0.35:              return "cone"
    if r < 1.3 and ro > 0.75:             return "sphere"
    if r < 1.5 and ro < 0.5:             return "box"
    if tv > 0.6:                          return "torus"
    return "capsule"

PRIMITIVE_TEMPLATE_MAP = {
    "cylinder": "primitives/cylinder_simple",
    "sphere":   "primitives/sphere_simple",
    "box":      "primitives/box_simple",
    "cone":     "primitives/cone_simple",
    "torus":    "primitives/torus_simple",
    "capsule":  "primitives/capsule_simple",
}
```

---

## 7. Medial Axis — `medial.py`

### Curved Spine Extraction

```python
def extract_medial_axis(stats: PartStats,
                        num_slices: int = 20) -> list[Vector]:
    import numpy as np
    positions = np.array([[s.position.x, s.position.y, s.position.z]
                          for s in stats.samples])
    axis = np.array([stats.long_axis.x, stats.long_axis.y, stats.long_axis.z])
    proj = positions.dot(axis)
    p_min, p_max = proj.min(), proj.max()
    width = (p_max - p_min) / num_slices
    medial = []
    for i in range(num_slices):
        mask = (proj >= p_min + i*width) & (proj < p_min + (i+1)*width)
        if mask.sum() > 0:
            medial.append(Vector(positions[mask].mean(axis=0)))
    return medial


def detect_bend_points(stats: PartStats, medial_axis: list[Vector],
                       threshold: float = 0.3) -> list[tuple[Vector, float]]:
    import math
    bends = []
    for i in range(1, len(medial_axis) - 1):
        prev  = (medial_axis[i]   - medial_axis[i-1]).normalized()
        curr  = (medial_axis[i+1] - medial_axis[i]).normalized()
        angle = math.acos(max(-1.0, min(1.0, prev.dot(curr))))
        if angle > threshold:
            bends.append((medial_axis[i], angle))
    return bends


def compute_transport_frames(stats: PartStats,
                             medial_axis: list[Vector]) -> list[tuple]:
    """Initial normal derived from mid_axis (2nd principal component)."""
    from field import parallel_transport_frames
    return parallel_transport_frames(medial_axis, stats.mid_axis)
```

---

## 8. Part Manifest — `manifest.py`

### Name Aliases

```python
NAME_ALIASES: dict[str, list[str]] = {
    "arm_upper":    ["arm_upper","upper_arm","upperarm","humerus","arm_u"],
    "arm_lower":    ["arm_lower","lower_arm","forearm","lowerarm","arm_l"],
    "hand":         ["hand","palm","mano"],
    "head":         ["head","skull","cranium","noggin"],
    "torso":        ["torso","chest","trunk","body","abdomen"],
    "leg_upper":    ["leg_upper","upper_leg","thigh","femur"],
    "leg_lower":    ["leg_lower","lower_leg","shin","calf","tibia"],
    "foot":         ["foot","feet","hoof","paw"],
    "barrel":       ["barrel","gun_barrel","tube"],
    "flat_panel":   ["panel","plate","slab","armor_plate"],
    "magazine_box": ["magazine","mag","clip"],
}
```

### Manifest Entry

```python
@dataclass
class ManifestEntry:
    part_name:        str
    stats:            PartStats
    medial_axis:      list[Vector]
    transport_frames: list[tuple]
    bend_points:      list[tuple[Vector, float]]
    template_id:      str | None
    primitive_type:   str
    match_type:       str           # "name"|"geometry"|"primitive"
    confidence:       str           # "high"|"medium"|"low"
    pose_confidence:  str
    mirror_candidate: str | None
    use_mirror:       bool          # always False by default
    flagged:          bool
    flag_reason:      str
```

### Build Manifest

```python
def build_manifest(obj: bpy.types.Object,
                   samples: list,
                   library: dict) -> dict[str, ManifestEntry]:
    from field import sharp_edge_flow_directions
    from medial import (extract_medial_axis, detect_bend_points,
                        compute_transport_frames)

    part_samples: dict[str, list] = {}
    for s in samples:
        if s.part_name:
            part_samples.setdefault(s.part_name, []).append(s)

    manifest = {}
    for part_name, p_samples in part_samples.items():
        stats = compute_part_stats(part_name, p_samples)
        if stats.hard_surface:
            stats.sharp_constraints = sharp_edge_flow_directions(obj)

        medial = extract_medial_axis(stats)
        frames = compute_transport_frames(stats, medial)
        bends  = detect_bend_points(stats, medial)

        template_id, match_type = name_match(part_name, library)
        confidence = "high" if match_type == "name" else "low"

        if not template_id:
            template_id, score = geometry_match(stats, library)
            match_type = "geometry" if template_id else "primitive"
            confidence = "medium" if score > 20 else "low"

        if not template_id:
            template_id = PRIMITIVE_TEMPLATE_MAP.get(stats.primitive_type)
            match_type  = "primitive"
            confidence  = "low"

        mirror = detect_mirror_candidate(part_name, part_samples.keys())
        flagged = (confidence in ("medium","low") or
                   stats.pose_confidence in ("medium","low"))

        manifest[part_name] = ManifestEntry(
            part_name=part_name, stats=stats,
            medial_axis=medial, transport_frames=frames, bend_points=bends,
            template_id=template_id, primitive_type=stats.primitive_type,
            match_type=match_type, confidence=confidence,
            pose_confidence=stats.pose_confidence,
            mirror_candidate=mirror, use_mirror=False,
            flagged=flagged,
            flag_reason=build_flag_reason(confidence, stats.pose_confidence,
                                          stats.hard_surface),
        )
    return manifest
```

### Name Match

```python
def name_match(part_name: str, library: dict) -> tuple[str|None, str]:
    normalized = part_name.lower()
    for suffix in ["_l","_r","_left","_right",".l",".r","_lft","_rgt"]:
        normalized = normalized.replace(suffix, "")
    normalized = normalized.strip("_")
    for template_id, aliases in NAME_ALIASES.items():
        if any(alias in normalized for alias in aliases):
            if template_id in library:
                return template_id, "name"
    return None, ""
```

### Geometry Match

```python
def geometry_match(stats: PartStats,
                   library: dict) -> tuple[str|None, float]:
    best_id, best_score = None, 0.0
    for tid, desc in library.items():
        if "patches" in desc.get("category",""): continue
        score = 0.0
        ratio_diff = abs(desc["expected_ratios"]["length_to_width"]
                         - stats.length_to_width)
        score += max(0, 30 - ratio_diff * 15)
        cv = desc.get("curvature_variance","medium")
        if cv=="low"    and stats.curvature_variance < 0.15: score += 15
        elif cv=="high" and stats.curvature_variance > 0.35: score += 15
        else: score += 7
        if desc.get("primitive_type","") == stats.primitive_type:   score += 20
        if desc.get("topology_intent","organic") == stats.topology_intent: score += 15
        if score > best_score:
            best_score = score; best_id = tid
    return (best_id, best_score) if best_score >= 20.0 else (None, 0.0)
```

### Mirror Candidate Detection

```python
def detect_mirror_candidate(part_name: str, all_names) -> str|None:
    lower = part_name.lower()
    pairs = [("_l","_r"),(".l",".r"),("_left","_right"),
             ("left_","right_"),("_lft","_rgt")]
    for a, b in pairs:
        if lower.endswith(a):
            c = part_name[:-len(a)] + b
            if c in all_names: return c
        if lower.endswith(b):
            c = part_name[:-len(b)] + a
            if c in all_names: return c
    return None
```

**Mirror is never assumed. It is always opt-in.** Even when a mirror candidate is detected, `use_mirror` defaults to `False`. Both sides are fitted independently. This correctly handles asymmetric poses, one-sided props, raised vs lowered arms, and characters with intentionally different anatomy. The artist enables mirroring explicitly from the panel only when the pose is genuinely symmetrical.

---

## 9. Template Library — `library.py`

### Descriptor Format

```json
{
  "id":              "arm_upper",
  "category":        "humanoid",
  "primitive_type":  "cylinder",
  "topology_intent": "organic",
  "tags":            ["limb","cylindrical","bilateral"],
  "poly_count":      120,
  "landmarks":       {"LM_root":"LM_root","LM_tip":"LM_tip"},
  "boundaries":      {"top":"BOUND_top","bottom":"BOUND_bottom"},
  "boundary_edge_counts": {"BOUND_top":8,"BOUND_bottom":8},
  "expected_ratios": {"length_to_width":3.2},
  "curvature_variance": "low",
  "stitch_targets": {
    "top":    ["shoulder","torso_shoulder_socket"],
    "bottom": ["arm_lower","elbow_patch"]
  }
}
```

### Vertex Group Convention in .blend Files

- `LM_<name>` — single vertex per landmark (joint centers, structural pivots)
- `BOUND_<name>` — all vertices in a boundary edge loop ring

Never use raw vertex indices across file boundaries — they break on mesh edits.

### Library Loader

```python
def load_library(library_path: str) -> dict:
    import os
    library = {}
    for root, dirs, files in os.walk(library_path):
        for fname in files:
            if fname.endswith(".json"):
                fpath = os.path.join(root, fname)
                with open(fpath,"r") as f:
                    desc = json.load(f)
                library[desc["id"]] = desc
                desc["_blend_path"] = fpath.replace(".json",".blend")
    return library

def append_template(blend_path: str, object_name: str) -> bpy.types.Object:
    with bpy.data.libraries.load(blend_path, link=False) as (src, dst):
        dst.objects = [object_name]
    obj = bpy.data.objects.get(object_name)
    if obj:
        bpy.context.collection.objects.link(obj)
    return obj
```

---

## 10. Template Deformer — `deformer.py`

### Full Part Placement Sequence

```python
def place_part(template_obj: bpy.types.Object,
               entry: ManifestEntry,
               sculpt_obj: bpy.types.Object) -> None:
    """
    Complete placement for one part:
    1. Align to medial axis direction + scale to bounding dims
    2. Curve deform along the spine (handles gross pose)
    3. Transport frame rotation (handles twist correction)  ← field step
    4. Shrinkwrap to sculpt surface (handles surface detail)
    """
    align_template_to_part(template_obj, entry)
    curve_deform_to_medial_axis(template_obj, entry.medial_axis)
    apply_transport_frame_rotation(template_obj, entry)
    shrinkwrap_to_sculpt(template_obj, sculpt_obj)
```

### Align Template to Medial Axis

```python
def align_template_to_part(template_obj: bpy.types.Object,
                           entry: ManifestEntry) -> None:
    if len(entry.medial_axis) < 2:
        return
    spine_dir = (entry.medial_axis[-1] - entry.medial_axis[0]).normalized()
    rot = Vector((0,0,1)).rotation_difference(spine_dir)
    template_obj.location           = entry.stats.centroid
    template_obj.rotation_mode      = 'QUATERNION'
    template_obj.rotation_quaternion = rot
    dims = entry.stats.dimensions
    template_obj.scale = (dims[1], dims[1], dims[0])
    bpy.context.view_layer.update()
```

### Curve Deform Along Medial Axis

```python
def curve_deform_to_medial_axis(template_obj: bpy.types.Object,
                                medial_axis: list[Vector]) -> None:
    curve_data = bpy.data.curves.new("retopo_spine", type='CURVE')
    curve_data.dimensions = '3D'
    spline = curve_data.splines.new('NURBS')
    spline.points.add(len(medial_axis) - 1)
    for i, pt in enumerate(medial_axis):
        spline.points[i].co = (*pt, 1.0)
    curve_obj = bpy.data.objects.new("retopo_spine", curve_data)
    bpy.context.collection.objects.link(curve_obj)
    mod = template_obj.modifiers.new("SpineDeform","CURVE")
    mod.object = curve_obj; mod.deform_axis = 'POS_Z'
    bpy.context.view_layer.objects.active = template_obj
    bpy.ops.object.modifier_apply(modifier="SpineDeform")
    bpy.data.objects.remove(curve_obj)
    bpy.data.curves.remove(curve_data)
```

### Apply Transport Frame Rotation Per Slice

This is the field correction step. After curve deformation bends the template along the spine, transport frames correct the rotational orientation of each cross-section ring, eliminating twist artifacts on posed geometry.

```python
def apply_transport_frame_rotation(template_obj: bpy.types.Object,
                                   entry: ManifestEntry) -> None:
    import numpy as np
    import mathutils

    if not entry.transport_frames:
        return

    mesh       = template_obj.data
    mw         = template_obj.matrix_world
    axis       = entry.stats.long_axis
    axis_np    = np.array([axis.x, axis.y, axis.z])
    positions  = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh.vertices])
    proj       = positions.dot(axis_np)
    proj_min   = proj.min()
    proj_range = proj.max() - proj_min + 1e-6
    num_frames = len(entry.transport_frames)

    for vi, v in enumerate(mesh.vertices):
        t    = (proj[vi] - proj_min) / proj_range
        fidx = min(int(t * num_frames), num_frames - 1)
        pos, tangent, normal, binormal = entry.transport_frames[fidx]
        target_mat = mathutils.Matrix([
            [binormal.x, normal.x, tangent.x, pos.x],
            [binormal.y, normal.y, tangent.y, pos.y],
            [binormal.z, normal.z, tangent.z, pos.z],
            [0,          0,        0,          1    ],
        ])
        v.co = (mw.inverted() @ target_mat) @ mathutils.Vector(
            (v.co.x, v.co.y, v.co.z, 1.0))

    mesh.update()
```

### Shrinkwrap Conform

```python
def shrinkwrap_to_sculpt(retopo_obj: bpy.types.Object,
                         sculpt_obj: bpy.types.Object,
                         offset: float = 0.001) -> None:
    mod = retopo_obj.modifiers.new("RetopSnap","SHRINKWRAP")
    mod.target                 = sculpt_obj
    mod.wrap_method            = "PROJECT"
    mod.use_project_z          = True
    mod.use_negative_direction = True
    mod.offset                 = offset
    bpy.context.view_layer.objects.active = retopo_obj
    bpy.ops.object.modifier_apply(modifier="RetopSnap")
```

---

## 11. Seam Graph — `seam.py`

### Data Structures

```python
from enum import Enum

class SeamState(Enum):
    OPEN         = "open"
    FILLED       = "filled"
    MERGED       = "merged"
    UNRESOLVABLE = "unresolvable"

@dataclass
class Seam:
    seam_id:       str
    node_a:        str
    node_b:        str | None
    boundary_a:    str
    boundary_b:    str | None
    edge_count_a:  int
    edge_count_b:  int | None
    state:         SeamState
    patch_chain:   list[str]
    gap_samples:   list          # FaceSamples in gap region
    flow_direction: Vector|None  # from local_cross_field
    patch_rotation: float|None   # pre-rotation in radians

@dataclass
class SeamGraph:
    nodes: dict[str, bpy.types.Object]
    seams: list[Seam]
```

### Build Seam Graph

```python
def build_seam_graph(manifest: dict,
                     library: dict,
                     placed_objects: dict,
                     all_samples: list) -> SeamGraph:
    graph = SeamGraph(nodes=placed_objects, seams=[])
    seen  = set()

    for part_name, entry in manifest.items():
        desc   = library.get(entry.template_id, {})
        stitch = desc.get("stitch_targets", {})
        bounds = desc.get("boundaries", {})

        for bound_key, targets in stitch.items():
            bound_group = bounds.get(bound_key)
            edge_count  = get_boundary_edge_count(
                placed_objects[part_name], bound_group)
            matched = False

            for target in targets:
                if target in manifest:
                    sid = tuple(sorted([part_name, target, bound_key]))
                    if sid in seen: continue
                    seen.add(sid)

                    td   = library.get(manifest[target].template_id, {})
                    tbk  = find_connecting_boundary(
                        td.get("stitch_targets",{}), part_name)
                    tbg  = td.get("boundaries",{}).get(tbk)
                    tec  = get_boundary_edge_count(placed_objects[target], tbg)
                    gap  = collect_gap_samples(
                        placed_objects[part_name], bound_group,
                        placed_objects[target],    tbg, all_samples)

                    graph.seams.append(Seam(
                        seam_id=str(sid), node_a=part_name, node_b=target,
                        boundary_a=bound_group, boundary_b=tbg,
                        edge_count_a=edge_count, edge_count_b=tec,
                        state=SeamState.OPEN, patch_chain=[],
                        gap_samples=gap, flow_direction=None,
                        patch_rotation=None,
                    ))
                    matched = True; break

            if not matched:
                graph.seams.append(Seam(
                    seam_id=f"{part_name}_{bound_key}_cap",
                    node_a=part_name, node_b=None,
                    boundary_a=bound_group, boundary_b=None,
                    edge_count_a=edge_count, edge_count_b=None,
                    state=SeamState.OPEN, patch_chain=[],
                    gap_samples=[], flow_direction=None, patch_rotation=None,
                ))
    return graph


def collect_gap_samples(obj_a, bound_a, obj_b, bound_b,
                        all_samples) -> list:
    verts_a = get_boundary_verts(obj_a, bound_a)
    verts_b = get_boundary_verts(obj_b, bound_b) if obj_b else []
    all_b   = verts_a + verts_b
    if not all_b: return []
    centroid = sum(all_b, Vector()) / len(all_b)
    radius   = max((v - centroid).length for v in all_b) * 1.5
    return [s for s in all_samples
            if (s.position - centroid).length < radius]


def get_boundary_edge_count(obj, vg_name: str) -> int:
    vg = obj.vertex_groups.get(vg_name)
    if not vg: return 0
    return sum(1 for v in obj.data.vertices
               if any(g.group == vg.index for g in v.groups))


def get_boundary_verts(obj, vg_name: str) -> list:
    vg = obj.vertex_groups.get(vg_name)
    if not vg: return []
    mw = obj.matrix_world
    return [mw @ v.co for v in obj.data.vertices
            if any(g.group == vg.index for g in v.groups)]
```

---

## 12. Patch Chain Solver — `patch_solver.py`

### Build Patch Graph

```python
def build_patch_graph(library: dict) -> dict:
    graph: dict[int, list] = {}
    for tid, desc in library.items():
        if "patches" not in desc.get("category",""): continue
        if desc.get("joint"): continue
        ca = desc.get("inlet",{}).get("edge_count")
        cb = desc.get("outlet",{}).get("edge_count")
        if ca and cb:
            graph.setdefault(ca,[]).append((cb,tid))
            graph.setdefault(cb,[]).append((ca,tid))
    return graph
```

### BFS Chain Solver

```python
def solve_patch_chain(count_a: int,
                      count_b: int|None,
                      library: dict) -> list[str]|None:
    if count_b is None:
        for tid, desc in library.items():
            if (desc.get("category","").startswith("patches/caps") and
                    desc.get("inlet",{}).get("edge_count") == count_a):
                return [tid]
        return None
    if count_a == count_b:
        return []
    from collections import deque
    graph   = build_patch_graph(library)
    queue   = deque([(count_a, [])])
    visited = {count_a}
    while queue:
        current, path = queue.popleft()
        for neighbor, pid in graph.get(current, []):
            new_path = path + [pid]
            if neighbor == count_b: return new_path
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, new_path))
    return None
```

### Compute Seam Orientation via Local Cross-Field

```python
def compute_seam_orientation(seam: Seam,
                              graph: SeamGraph,
                              library: dict) -> Vector|None:
    """
    Computes dominant flow direction in the gap region.
    Uses boundary edge directions of adjacent templates as field constraints.
    Falls back to None (bounding box orientation) if too few constraints.
    """
    from field import local_cross_field, extract_boundary_edge_directions
    from constants import FIELD_MIN_CONSTRAINTS

    if not seam.gap_samples:
        return None

    constraints = []
    obj_a = graph.nodes.get(seam.node_a)
    if obj_a and seam.boundary_a:
        constraints += extract_boundary_edge_directions(obj_a, seam.boundary_a)
    if seam.node_b:
        obj_b = graph.nodes.get(seam.node_b)
        if obj_b and seam.boundary_b:
            constraints += extract_boundary_edge_directions(obj_b, seam.boundary_b)

    if len(constraints) < FIELD_MIN_CONSTRAINTS:
        return None

    return local_cross_field(seam.gap_samples, constraints)


def solve_all_seams(graph: SeamGraph, library: dict) -> SeamGraph:
    for seam in graph.seams:
        if seam.state != SeamState.OPEN:
            continue
        chain = solve_patch_chain(
            seam.edge_count_a, seam.edge_count_b, library)
        if chain is None:
            seam.state = SeamState.UNRESOLVABLE
        else:
            seam.patch_chain    = chain
            seam.flow_direction = compute_seam_orientation(seam, graph, library)
            seam.state          = SeamState.FILLED
    return graph
```

---

## 13. Stitcher — `stitcher.py`

### Place Patch Chain With Field Orientation

```python
def place_patch_chain(seam: Seam,
                      graph: SeamGraph,
                      library: dict,
                      sculpt_obj: bpy.types.Object,
                      offset: float = 0.001) -> list[bpy.types.Object]:
    placed       = []
    bound_verts_a = get_boundary_verts(graph.nodes[seam.node_a], seam.boundary_a)
    gap_center    = sum(bound_verts_a, Vector()) / len(bound_verts_a)

    if seam.node_b:
        bound_verts_b = get_boundary_verts(graph.nodes[seam.node_b], seam.boundary_b)
        gap_center = (gap_center +
                      sum(bound_verts_b, Vector()) / len(bound_verts_b)) / 2

    for patch_id in seam.patch_chain:
        desc      = library[patch_id]
        patch_obj = append_template(desc["_blend_path"], patch_id)
        patch_obj.location = gap_center
        if seam.flow_direction:
            orient_patch_to_field(patch_obj, seam.flow_direction)
        shrinkwrap_to_sculpt(patch_obj, sculpt_obj, offset)
        placed.append(patch_obj)

    return placed


def orient_patch_to_field(patch_obj: bpy.types.Object,
                           flow_direction: Vector) -> None:
    """Pre-rotates patch primary axis (+Y local) to match field flow direction."""
    import mathutils
    rot = Vector((0,1,0)).rotation_difference(flow_direction)
    patch_obj.rotation_mode      = 'QUATERNION'
    patch_obj.rotation_quaternion = rot
    bpy.context.view_layer.update()
```

### System-Wide Finalize Pass

```python
def finalize_retopo(graph: SeamGraph,
                    patch_objects: list,
                    sculpt_obj: bpy.types.Object,
                    merge_dist: float = 0.001) -> bpy.types.Object:
    """
    Joins all templates and patches into one mesh.
    Runs a single system-wide Shrinkwrap — avoids floating point drift
    that accumulates from multiple per-piece applications.
    Merges all stitched boundaries by distance.
    """
    all_objects = list(graph.nodes.values()) + patch_objects
    bpy.ops.object.select_all(action='DESELECT')
    for obj in all_objects: obj.select_set(True)
    bpy.context.view_layer.objects.active = all_objects[0]
    bpy.ops.object.join()
    retopo_obj = bpy.context.view_layer.objects.active
    retopo_obj.name = "MelioraRetopo_Result"
    shrinkwrap_to_sculpt(retopo_obj, sculpt_obj)
    bpy.context.view_layer.objects.active = retopo_obj
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=merge_dist)
    bpy.ops.object.mode_set(mode='OBJECT')
    return retopo_obj
```

---

## 14. Operators — `ui/operators.py`

| Operator ID | Label | Runs |
|---|---|---|
| `meliora.analyze_mesh` | Analyze Mesh | normalize → sample → coverage → classify → medial → manifest |
| `meliora.build_retopo` | Build Retopo | library query → deform → seam graph → patch solve → patch place |
| `meliora.finalize` | Finalize | join → shrinkwrap → merge |
| `meliora.override_template` | Override Template | Replaces template for one manifest entry |
| `meliora.override_patch` | Override Patch | Replaces patch chain for one seam |
| `meliora.rerun_part` | Re-run Part | Reprocesses one part; others untouched |
| `meliora.toggle_mirror` | Toggle Mirror | Sets use_mirror on a manifest entry |
| `meliora.validate_library` | Validate Library | Checks all stitch_targets resolve |

---

## 15. Panel — `ui/panel.py`

Location: `VIEW_3D > N-Panel > Meliora Retopo`

```
[ Meliora Retopo ]

Sculpt Object:      [dropdown]
Library Path:       [file picker]
Field Orientation:  [✓]   Field Weight: [1.0]

[ Analyze Mesh ]

─── Part Manifest ──────────────────────────────────────────────
  ✅ arm_upper_L   →  arm_upper    name   pose:high
  ⚠️  arm_upper_R   →  arm_upper    name   pose:medium  [Override][Re-run]
  ✅ torso         →  torso        name   pose:high
  🟠 barrel_01     →  barrel       geo    hard surface  [Override][Re-run]
  ❌ thing_01      →  UNRESOLVED                        [Pick Manually]

─── Options ────────────────────────────────────────────────────
  □ Show Overlays
  Merge Distance:    [0.001]
  Shrinkwrap Offset: [0.001]
  Medial Slices:     [20   ]

[ Build Retopo ]

─── Seam Status ────────────────────────────────────────────────
  ✅ arm_upper_L ↔ arm_lower_L   8→8    flow:computed
  ✅ arm_upper_R ↔ torso         8→12   flow:computed
  🟠 barrel_01  ↔ stock_01       8→6    flow:sharp edge
  ❌ thing_01   ↔ torso          UNRESOLVABLE          [Manual Patch]

[ Finalize ]
```

### Overlay Colors

- **Green** — high confidence + high pose confidence
- **Yellow** — medium confidence or pose
- **Orange** — hard surface, field constraints active
- **Red** — unresolved or unresolvable
- **Blue** — flagged for artist review

---

## 16. Constants — `constants.py`

```python
# Curvature thresholds
CURVATURE_LOW_THRESHOLD  = 0.15
CURVATURE_HIGH_THRESHOLD = 0.35
HARD_SURFACE_CV_MAX      = 0.05
HARD_SURFACE_TV_MAX      = 0.05

# Shape classification
LENGTH_TO_WIDTH_LIMB     = 2.5
LENGTH_TO_WIDTH_BOXY     = 1.5
ROUNDNESS_SPHERE         = 0.75
ROUNDNESS_CYLINDER       = 0.65
TAPER_CONE               = 0.35
THICKNESS_VARIANCE_TORUS = 0.6

# Pose confidence (eigenvalue ratio)
POSE_CONFIDENCE_HIGH     = 3.0
POSE_CONFIDENCE_MEDIUM   = 1.5

# Medial axis
MEDIAL_AXIS_SLICES       = 20
BEND_POINT_THRESHOLD     = 0.3   # radians

# Coverage
FIBONACCI_BASE_POSITIONS = 26
BLIND_SPOT_MIN_DIST_RATIO= 0.2
SCANNER_VISIBILITY_DOT   = 0.1

# Library matching
GEOMETRY_MATCH_THRESHOLD = 20.0

# Hard surface
SHARP_EDGE_ANGLE         = 1.2   # radians (~70 degrees)

# Finalize
SHRINKWRAP_OFFSET        = 0.001
MERGE_DISTANCE           = 0.001

# Field
FIELD_MIN_CONSTRAINTS    = 2
CROSS_FIELD_DIST_POWER   = 2.0
```

---

## 17. Build Order for Claude Code

Implement in this exact order. Each module has real dependencies on the previous.

1. `constants.py`
2. `normalize.py`
3. `sampler.py`
4. `coverage.py`
5. **`field.py`** ← no bpy dependencies; can be unit tested standalone
6. `classifier.py` (imports field)
7. `medial.py` (imports field)
8. `library.py`
9. `manifest.py` (imports field, classifier, medial, library)
10. `deformer.py` (imports field)
11. `seam.py` (imports field)
12. `patch_solver.py` (imports field, seam)
13. `stitcher.py`
14. `ui/operators.py`
15. `ui/overlays.py`
16. `ui/panel.py`
17. `__init__.py`

### Testing Checkpoints

| After | Test |
|---|---|
| sampler + coverage | Print sample count on UV sphere; verify all normals point outward |
| **field.py** | Construct synthetic medial axis; verify transport frames have zero twist on straight line, smooth rotation on curve |
| classifier | Print primitive_type and topology_intent on known shapes |
| manifest | Print full manifest for 2-part test sculpt (arm + torso vertex groups) |
| deformer | Place arm_upper on a raised arm; verify loop rings face correct direction |
| patch_solver | Solve 8→12 seam; verify chain returns correct patch IDs and flow_direction is not None |
| stitcher | Full pipeline on minimal sculpt; inspect for open boundaries and topology twist |

---

## 18. Minimum Viable Library Set

Build in this order. Sufficient to prove the full pipeline end-to-end.

**Templates**
- `arm_upper` — 8-edge boundaries top and bottom, ~120 faces
- `torso` — 12-edge shoulder sockets, 12-edge hip sockets, ~240 faces
- `primitives/cylinder_simple` — 8-edge both ends, ~80 faces
- `primitives/sphere_simple` — quad sphere, ~96 faces

**Patches**
- `patches/transition/8_to_8` — identity strip
- `patches/transition/8_to_12` — expansion
- `patches/transition/12_to_8` — reduction
- `patches/caps/stump_cap_8` — open end terminator

---

## 19. Library Source Assets

All template meshes must be CC0 licensed. Post-processing to add `LM_` and `BOUND_` vertex groups is required before any source mesh is a valid library entry.

### Source 1 — Blender Studio Human Base Meshes
**License:** CC0  
**Format:** Native `.blend` — no conversion required  
**URL:** https://developer.blender.org/docs/features/asset_bundles/human_base_meshes/  
**Coverage:** Realistic and stylized human characters. All-quad closed volumes. Minimal poles. Optimized for Multiresolution subdivision sculpting.  
**Use for:** All `humanoid/` templates  
**Post-processing:** Separate by region → add vertex groups → reduce density if needed → save per-part `.blend` + `.json`

### Source 2 — TheBaseMesh.com
**License:** CC0  
**Format:** OBJ, FBX, GLB → import to Blender → save as `.blend`  
**URL:** https://www.thebasemesh.com/  
**Coverage:** 1,100+ meshes — humans, animals, props, weapons, vehicles, furniture, environments. Real-world scale, basic UVs.  
**Use for:** `hard_surface/`, `animals/`, `props/` templates  
**Post-processing:** Import → verify quads → fix tris/ngons → add vertex groups → assign topology_intent → save `.blend` + `.json`

### Source 3 — Blender Studio Realistic Human Base (Project Heist)
**License:** CC-BY (attribution required)  
**Format:** Native `.blend`  
**URL:** https://studio.blender.org/training/realistic-human-research/use-of-base-meshes/  
**Coverage:** Complete realistic male. Face sets per body region map directly to the vertex group structure needed.  
**Attribution:** "Human base mesh courtesy of Blender Studio (CC-BY)" — include in addon README.

### What NOT to Use
- **Reallusion CC Base** — EULA prohibits marketplace resale of derived characters. Personal testing only.
- **AI-generated meshes** — topology correctness for animation unverifiable without per-mesh manual review.
- **CGTrader / TurboSquid free models** — per-model license verification required. Most are not CC0.

### Import Processing Script

Run in Blender Scripting workspace after importing any source mesh.

```python
import bpy, json, os

# ── Configure per mesh ──────────────────────────────
PART_NAME       = "arm_upper"
CATEGORY        = "humanoid"
OUTPUT_DIR      = "//meliora_retopo/library/humanoid/"
PRIMITIVE_TYPE  = "cylinder"
TOPOLOGY_INTENT = "organic"
LENGTH_TO_WIDTH = 3.2
CURVATURE_VAR   = "low"
STITCH_TARGETS  = {
    "top":    ["shoulder","torso_shoulder_socket"],
    "bottom": ["arm_lower","elbow_patch"],
}
LANDMARK_VERTS  = {"LM_root":[42],"LM_tip":[78]}
BOUNDARY_VERTS  = {
    "BOUND_top":   [0,1,2,3,4,5,6,7],
    "BOUND_bottom":[79,80,81,82,83,84,85,86],
}
# ────────────────────────────────────────────────────

obj = bpy.context.active_object
obj.name = PART_NAME

def add_vg(name, indices):
    vg = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
    vg.add(indices, 1.0, 'REPLACE')

for n,v in LANDMARK_VERTS.items(): add_vg(n,v)
for n,v in BOUNDARY_VERTS.items(): add_vg(n,v)

os.makedirs(bpy.path.abspath(OUTPUT_DIR), exist_ok=True)
blend_path = bpy.path.abspath(OUTPUT_DIR + PART_NAME + ".blend")
bpy.ops.wm.save_as_mainfile(filepath=blend_path, copy=True)

descriptor = {
    "id":PART_NAME,"category":CATEGORY,
    "primitive_type":PRIMITIVE_TYPE,"topology_intent":TOPOLOGY_INTENT,
    "tags":[PRIMITIVE_TYPE,TOPOLOGY_INTENT],
    "poly_count":len(obj.data.polygons),
    "landmarks":{k:k for k in LANDMARK_VERTS},
    "boundaries":{k:k for k in BOUNDARY_VERTS},
    "boundary_edge_counts":{k:len(v) for k,v in BOUNDARY_VERTS.items()},
    "expected_ratios":{"length_to_width":LENGTH_TO_WIDTH},
    "curvature_variance":CURVATURE_VAR,
    "stitch_targets":STITCH_TARGETS,
}
json_path = bpy.path.abspath(OUTPUT_DIR + PART_NAME + ".json")
with open(json_path,"w") as f: json.dump(descriptor,f,indent=2)
print(f"Saved: {blend_path}\nSaved: {json_path}")
```

---

## 20. Patch Generation Scripts

Run each in Blender Scripting workspace. Each script clears the scene, builds the patch, sets vertex groups, saves the `.blend`, and writes the `.json`. Set `OUTPUT_DIR` before running.

---

### `8_to_8` — Identity Pass-Through

```python
import bpy,bmesh,json,os,math
from mathutils import Vector
OUTPUT_DIR="//meliora_retopo/library/patches/transition/"; PATCH_ID="8_to_8"
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
bm=bmesh.new()
rings=[]
for z in [0.0,0.2]:
    r=[bm.verts.new(Vector((math.cos(2*math.pi*i/8)*0.5,math.sin(2*math.pi*i/8)*0.5,z))) for i in range(8)]
    rings.append(r)
for i in range(8):
    n=(i+1)%8; bm.faces.new([rings[0][i],rings[0][n],rings[1][n],rings[1][i]])
mesh=bpy.data.meshes.new(PATCH_ID); bm.to_mesh(mesh); bm.free()
obj=bpy.data.objects.new(PATCH_ID,mesh); bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active=obj
def vg(n,i): g=obj.vertex_groups.new(name=n); g.add(i,1.0,'REPLACE')
vg("BOUND_inlet",list(range(8))); vg("BOUND_outlet",list(range(8,16)))
os.makedirs(bpy.path.abspath(OUTPUT_DIR),exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".blend"),copy=True)
with open(bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".json"),"w") as f:
    json.dump({"id":PATCH_ID,"category":"patches/transition",
               "inlet":{"boundary":"BOUND_inlet","edge_count":8},
               "outlet":{"boundary":"BOUND_outlet","edge_count":8},
               "directional":False,"joint":False,"tags":["transition","identity"]},f,indent=2)
print(f"Done: {PATCH_ID}")
```

---

### `8_to_12` — Loop Expansion

```python
import bpy,bmesh,json,os,math
from mathutils import Vector
OUTPUT_DIR="//meliora_retopo/library/patches/transition/"; PATCH_ID="8_to_12"
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
bm=bmesh.new()
def ring(n,z,r=0.5): return [bm.verts.new(Vector((math.cos(2*math.pi*i/n)*r,math.sin(2*math.pi*i/n)*r,z))) for i in range(n)]
bot=ring(8,0.0); mid=ring(12,0.15); top=ring(12,0.3)
fm=[(0,1,0,1),(1,2,1,2),(2,None,2,3),(2,3,3,4),(3,4,4,5),(4,None,5,6),
    (4,5,6,7),(5,6,7,8),(6,None,8,9),(6,7,9,10),(7,0,10,11),(0,None,11,0)]
for b0,b1,m0,m1 in fm:
    if b1 is None: bm.faces.new([bot[b0],mid[m0],mid[m1]])
    else: bm.faces.new([bot[b0],bot[b1],mid[m1],mid[m0]])
for i in range(12):
    n=(i+1)%12; bm.faces.new([mid[i],mid[n],top[n],top[i]])
mesh=bpy.data.meshes.new(PATCH_ID); bm.to_mesh(mesh); bm.free()
obj=bpy.data.objects.new(PATCH_ID,mesh); bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active=obj
def vg(n,i): g=obj.vertex_groups.new(name=n); g.add(i,1.0,'REPLACE')
vg("BOUND_inlet",list(range(8))); vg("BOUND_outlet",list(range(20,32)))
os.makedirs(bpy.path.abspath(OUTPUT_DIR),exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".blend"),copy=True)
with open(bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".json"),"w") as f:
    json.dump({"id":PATCH_ID,"category":"patches/transition",
               "inlet":{"boundary":"BOUND_inlet","edge_count":8},
               "outlet":{"boundary":"BOUND_outlet","edge_count":12},
               "directional":False,"joint":False,"tags":["transition","expansion"]},f,indent=2)
print(f"Done: {PATCH_ID}")
```

---

### `12_to_8` — Loop Reduction

```python
import bpy,bmesh,json,os,math
from mathutils import Vector
OUTPUT_DIR="//meliora_retopo/library/patches/transition/"; PATCH_ID="12_to_8"
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
bm=bmesh.new()
def ring(n,z,r=0.5): return [bm.verts.new(Vector((math.cos(2*math.pi*i/n)*r,math.sin(2*math.pi*i/n)*r,z))) for i in range(n)]
bot=ring(12,0.0); mid=ring(8,0.15); top=ring(8,0.3)
fm=[(0,1,0,1),(1,2,1,2),(2,3,None,2),(3,4,2,3),(4,5,3,4),(5,6,None,4),
    (6,7,4,5),(7,8,5,6),(8,9,None,6),(9,10,6,7),(10,11,7,0),(11,0,None,0)]
for b0,b1,m0,m1 in fm:
    if m0 is None: bm.faces.new([bot[b0],bot[b1],mid[m1]])
    else: bm.faces.new([bot[b0],bot[b1],mid[m1],mid[m0]])
for i in range(8):
    n=(i+1)%8; bm.faces.new([mid[i],mid[n],top[n],top[i]])
mesh=bpy.data.meshes.new(PATCH_ID); bm.to_mesh(mesh); bm.free()
obj=bpy.data.objects.new(PATCH_ID,mesh); bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active=obj
def vg(n,i): g=obj.vertex_groups.new(name=n); g.add(i,1.0,'REPLACE')
vg("BOUND_inlet",list(range(12))); vg("BOUND_outlet",list(range(20,28)))
os.makedirs(bpy.path.abspath(OUTPUT_DIR),exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".blend"),copy=True)
with open(bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".json"),"w") as f:
    json.dump({"id":PATCH_ID,"category":"patches/transition",
               "inlet":{"boundary":"BOUND_inlet","edge_count":12},
               "outlet":{"boundary":"BOUND_outlet","edge_count":8},
               "directional":False,"joint":False,"tags":["transition","reduction"]},f,indent=2)
print(f"Done: {PATCH_ID}")
```

---

### `stump_cap_8` — 8-Edge End Cap

```python
import bpy,bmesh,json,os,math
from mathutils import Vector
OUTPUT_DIR="//meliora_retopo/library/patches/caps/"; PATCH_ID="stump_cap_8"
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
bm=bmesh.new()
ring=[bm.verts.new(Vector((math.cos(2*math.pi*i/8)*0.5,math.sin(2*math.pi*i/8)*0.5,0.0))) for i in range(8)]
inner=[bm.verts.new(Vector((math.cos(2*math.pi*i/8)*0.15,math.sin(2*math.pi*i/8)*0.15,0.1))) for i in range(8)]
pole=bm.verts.new(Vector((0.0,0.0,0.15)))
for i in range(8):
    n=(i+1)%8; bm.faces.new([ring[i],ring[n],inner[n],inner[i]])
for i in range(8):
    n=(i+1)%8; bm.faces.new([inner[i],inner[n],pole])
mesh=bpy.data.meshes.new(PATCH_ID); bm.to_mesh(mesh); bm.free()
obj=bpy.data.objects.new(PATCH_ID,mesh); bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active=obj
def vg(n,i): g=obj.vertex_groups.new(name=n); g.add(i,1.0,'REPLACE')
vg("BOUND_inlet",list(range(8))); vg("LM_pole",[16])
os.makedirs(bpy.path.abspath(OUTPUT_DIR),exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".blend"),copy=True)
with open(bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".json"),"w") as f:
    json.dump({"id":PATCH_ID,"category":"patches/caps",
               "inlet":{"boundary":"BOUND_inlet","edge_count":8},"outlet":None,
               "directional":False,"joint":False,"tags":["cap","terminal"]},f,indent=2)
print(f"Done: {PATCH_ID}")
```

---

### `pole_5` — Five-Way Junction

**Note:** Boundary definitions generated correctly. Central junction geometry requires a manual cleanup pass in Blender to ensure a clean animatable 5-pole. This is the only patch that is not production-ready as generated.

```python
import bpy,bmesh,json,os,math
from mathutils import Vector
OUTPUT_DIR="//meliora_retopo/library/patches/joints/"; PATCH_ID="pole_5"
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
bm=bmesh.new()
def ring(cx,cy,cz,r=0.3,n=8): return [bm.verts.new(Vector((cx+math.cos(2*math.pi*i/n)*r,cy+math.sin(2*math.pi*i/n)*r,cz))) for i in range(n)]
arm=ring(0.0,0.6,0.0); tl=ring(-0.6,-0.3,0.0); tr=ring(0.6,-0.3,0.0)
center=bm.verts.new(Vector((0.0,0.0,0.0)))
for rv in [arm,tl,tr]:
    for i in range(8): bm.faces.new([rv[i],rv[(i+1)%8],center])
mesh=bpy.data.meshes.new(PATCH_ID); bm.to_mesh(mesh); bm.free()
obj=bpy.data.objects.new(PATCH_ID,mesh); bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active=obj
def vg(n,i): g=obj.vertex_groups.new(name=n); g.add(i,1.0,'REPLACE')
vg("BOUND_arm",list(range(8))); vg("BOUND_torso_left",list(range(8,16))); vg("BOUND_torso_right",list(range(16,24))); vg("LM_pole",[24])
os.makedirs(bpy.path.abspath(OUTPUT_DIR),exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".blend"),copy=True)
with open(bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".json"),"w") as f:
    json.dump({"id":PATCH_ID,"category":"patches/joints",
               "inlets":[{"boundary":"BOUND_arm","edge_count":8},
                          {"boundary":"BOUND_torso_left","edge_count":8},
                          {"boundary":"BOUND_torso_right","edge_count":8}],
               "outlets":[],"directional":True,"joint":True,
               "tags":["shoulder","hip","junction","5-pole"],
               "placement_hint":{"align_to":"long_axis","normal_source":"gap_centroid"}},f,indent=2)
print(f"Done: {PATCH_ID} — MANUAL CLEANUP REQUIRED at pole junction")
```

---

### `finger_tip` — 4-Edge Finger Cap

```python
import bpy,bmesh,json,os,math
from mathutils import Vector
OUTPUT_DIR="//meliora_retopo/library/patches/caps/"; PATCH_ID="finger_tip"
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
bm=bmesh.new()
ring=[bm.verts.new(Vector((math.cos(2*math.pi*i/4)*0.15,math.sin(2*math.pi*i/4)*0.15,0.0))) for i in range(4)]
pole=bm.verts.new(Vector((0.0,0.0,0.1)))
for i in range(4): bm.faces.new([ring[i],ring[(i+1)%4],pole])
mesh=bpy.data.meshes.new(PATCH_ID); bm.to_mesh(mesh); bm.free()
obj=bpy.data.objects.new(PATCH_ID,mesh); bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active=obj
def vg(n,i): g=obj.vertex_groups.new(name=n); g.add(i,1.0,'REPLACE')
vg("BOUND_inlet",list(range(4))); vg("LM_pole",[4])
os.makedirs(bpy.path.abspath(OUTPUT_DIR),exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".blend"),copy=True)
with open(bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".json"),"w") as f:
    json.dump({"id":PATCH_ID,"category":"patches/caps",
               "inlet":{"boundary":"BOUND_inlet","edge_count":4},"outlet":None,
               "directional":False,"joint":False,"tags":["cap","finger","terminal"]},f,indent=2)
print(f"Done: {PATCH_ID}")
```

---

### `flat_grid` — Open Surface Patch

```python
import bpy,bmesh,json,os
from mathutils import Vector
OUTPUT_DIR="//meliora_retopo/library/patches/surface/"; PATCH_ID="flat_grid"
bpy.ops.object.select_all(action='SELECT'); bpy.ops.object.delete()
bm=bmesh.new()
R,C=5,5
verts=[[bm.verts.new(Vector((c*0.25,r*0.25,0.0))) for c in range(C)] for r in range(R)]
for r in range(R-1):
    for c in range(C-1): bm.faces.new([verts[r][c],verts[r][c+1],verts[r+1][c+1],verts[r+1][c]])
mesh=bpy.data.meshes.new(PATCH_ID); bm.to_mesh(mesh); bm.free()
obj=bpy.data.objects.new(PATCH_ID,mesh); bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active=obj
def vg(n,i): g=obj.vertex_groups.new(name=n); g.add(i,1.0,'REPLACE')
vg("BOUND_bottom",[verts[0][c].index for c in range(C)])
vg("BOUND_top",[verts[R-1][c].index for c in range(C)])
vg("BOUND_left",[verts[r][0].index for r in range(R)])
vg("BOUND_right",[verts[r][C-1].index for r in range(R)])
os.makedirs(bpy.path.abspath(OUTPUT_DIR),exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".blend"),copy=True)
with open(bpy.path.abspath(OUTPUT_DIR+PATCH_ID+".json"),"w") as f:
    json.dump({"id":PATCH_ID,"category":"patches/surface",
               "boundaries":{"bottom":{"boundary":"BOUND_bottom","edge_count":4},
                              "top":{"boundary":"BOUND_top","edge_count":4},
                              "left":{"boundary":"BOUND_left","edge_count":4},
                              "right":{"boundary":"BOUND_right","edge_count":4}},
               "directional":False,"joint":False,"tags":["surface","flat","panel","hard_surface"]},f,indent=2)
print(f"Done: {PATCH_ID}")
```

---

### Running the Scripts

1. Blender → `Scripting` workspace → `New`
2. Paste one script, set `OUTPUT_DIR`, `Run Script`
3. Verify result in 3D Viewport before running the next

### Patch Expansion Priority

| Priority | ID | Category | Notes |
|---|---|---|---|
| 1 | `6_to_8` | transition | Face/head region |
| 2 | `8_to_6` | transition | Reverse |
| 3 | `4_to_8` | transition | Finger root to palm |
| 4 | `stump_cap_12` | caps | Torso open ends |
| 5 | `stump_cap_4` | caps | Alternate finger/toe |
| 6 | `elbow_bend` | joints | Directional bend, 8-edge |
| 7 | `knee_bend` | joints | Same, different proportions |
| 8 | `convex_wrap` | surface | Curved organic fill |
| 9 | `panel_line` | hard_surface | Crease support |
| 10 | `inset_square` | hard_surface | Boolean inset support |
| 11 | `corner_support` | hard_surface | SubD corner crease |

---

## Notes for Claude Code

- `field.py` has zero `bpy` dependencies. Implement and unit test it completely before touching any other module. Test `parallel_transport_frames` with a straight line (expect zero twist), a 90-degree bend (expect smooth rotation), and a full helix (expect consistent frame propagation with no flip).
- `BVHTree` import: `from mathutils.bvhtree import BVHTree`
- `Vector` import: `from mathutils import Vector`
- `Quaternion` import: `from mathutils import Quaternion`
- Never use raw vertex indices across file boundaries — always named vertex groups.
- All `bpy.ops` calls require correct context. Assign `bpy.context.view_layer.objects.active` before any operator that needs an active object.
- `apply_transport_frame_rotation` modifies vertex positions directly on mesh data. Always call `mesh.update()` after all vertex modifications in a loop.
- `local_cross_field` requires at least `FIELD_MIN_CONSTRAINTS` boundary edge directions to be reliable. If below threshold, log the fallback and use bounding-box orientation — never silently fail.
- `solve_all_seams` must never silently fail. Unresolvable seams must be set to `SeamState.UNRESOLVABLE` and surfaced in the panel with a red indicator. The artist must always know what the system could not solve.
- The `pole_5` patch is the only manually-finished asset in the minimum viable library. Document this in the addon README so users generating the library from scratch know to do the cleanup pass.
- Numpy is available as `import numpy as np` inside Blender's Python environment.
