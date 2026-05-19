# Meliora Retopo v3 — Field-First Spec

**Version:** 3.0 (supersedes v2.0)
**Target:** Blender 4.2 LTS through 5.1+
**Python:** 3.11 (4.x) and 3.13 (5.1+) — Blender bundles both
**Dependencies:** numpy, scipy.sparse (bundled by Blender)

---

## 0. Why v3 exists

The v2 spec required pre-painted vertex groups and a curated template library. In practice:

* Most artists finish a sculpt and want one button — they don't paint named regions first.
* Without `arm_upper.blend`, `torso.blend`, etc., the manifest cascade falls through to sphere/cylinder primitives. Real result on a 401k-vertex humanoid: 8 overlapping spheres, no inter-part topology, unusable as retopo.
* Templates fight the field rather than collaborate with it: the field corrects rotation *of an already-baked template*, which means it can't decide *where* loops should run, only how they should orient.

v3 inverts the architecture: **the field is the primary topology generator**. Patches become *optional prescribed singularities* that the field solver respects, not pre-baked meshes that get warped. No vertex groups required. No library required for the one-click path. Patches and the library remain available for the artist who wants anatomical precision.

The v3 design target is *to outperform ZRemesher, QuadRemesher, Quadriflow, and Instant Meshes on quality and on workflow*. Each design choice maps to a documented limitation of those tools.

---

## 1. Design principles

| # | Principle | Maps to |
| --- | --- | --- |
| P1 | One-click works on any closed organic mesh, with no vertex groups, no library, no manual setup. | Quadriflow hangs, ZRemesher guides broken. |
| P2 | Sub-second iterative preview. Parameter scrubbing must update the visible quad mesh in < 1 second on a 200k-tri input. | RetopoFlow "so slow it's practically impossible", Quadriflow 40-minute hangs. |
| P3 | Exact quad count when requested. The user-set target is a constraint, not a hint. | QuadRemesher docs admit "approximately"; LOD authoring is broken. |
| P4 | Working symmetry: a centerline edge loop is guaranteed; the seam never holes. | Quadriflow T70342 / T79778 / Blender #136593. |
| P5 | Per-region density via weight paint that actually tracks. Painted 2.0× density produces 2.0× more quads, not "roughly more". | ZRemesher polypaint "unusable"; no tool offers this correctly. |
| P6 | Anatomical poles placed automatically: 5-pole at shoulder cap, 3-pole at finger root, no poles in mouth/eyelid/knee. | "Why is there a pole inside the mouth bag?" complaint, universal. |
| P7 | Sharp edges survive. Hard-surface input is a first-class case, not an afterthought. | ZRemesher rounds, Quadriflow's "Preserve Sharp" creates triangle holes. |
| P8 | Artist control is opt-in and additive: pin a loop, sketch a curve, mask a region, prescribe a patch. None of these are required to get a usable output. | RetopoFlow per-tool pinning, ZRemesher guide neglect. |
| P9 | Failure modes are surfaced, not silent. Non-meshable field configurations are diagnosed and either repaired or shown to the artist with a fix suggestion. | Quadriflow's "submit and pray" UX. |
| P10 | The code is the documentation. Each algorithm in v3 maps 1:1 to a published paper; the implementation comments cite the equation numbers. | Auditability + future contributors. |

---

## 2. Mathematical foundations (and citations)

Every numerical step in v3 is a recognized algorithm. We do not invent math; we compose published methods into a new pipeline.

### 2.1 The cross-field — Octahedral frames

A *4-RoSy cross field* on a triangulated surface is, per face, a unit vector defined modulo 90° rotation (the four "cross" directions). Following Palmer/Bommes/Solomon, *Octahedral Frames for Feature-Aligned Cross Fields* (ACM TOG 2020), we lift this to a vector in a 9-dimensional ambient space:

`f_face ∈ ℝ⁹`, constrained to lie on the **octahedral variety** `V₄` — the orbit of `(1,0,0,0,0,0,0,0,0)` under the octahedral rotation group, identified with the symmetric traceless 4-tensors over the face's tangent plane.

The smoothing energy is

`E_smooth(F) = Σ_{edges (i,j)} w_ij · ‖f_i − R_ij f_j‖²`

where `R_ij` is the parallel-transport rotation from face j to face i (computed from face normals + shared-edge tangent), and `w_ij` is the cotangent weight from the discrete Laplacian.

Feature alignment is a hard constraint, not a penalty:

`f_face ∈ V₄ ∩ {f : f aligns with feature direction d}` when the face is incident to a sharp edge.

This is a convex problem after the variety constraint is relaxed to a unit-norm constraint and projected back at each iteration. We solve it as a generalized eigenvalue problem — the smoothest section is the smallest eigenvector of the connection Laplacian `L_∇`. See Knöppel/Crane/Pinkall *Globally Optimal Direction Fields* (ACM TOG 2013) for the closed-form solution.

**Why octahedral over GODF directly:** GODF gives only the *smoothest* field. Octahedral frames let us add feature constraints to the same convex energy without breaking convexity, which is the foundation P7 needs.

### 2.2 Curvature alignment — NeurCross-style Hessian

Following Dong et al. *NeurCross: Neural Cross Fields via SDF Hessian* (ACM TOG 2025), we obtain principal curvature directions from the **Hessian of a signed distance field** rather than from noisy mesh second derivatives.

For each face center `p`, evaluate `H = ∇²φ(p)` where `φ` is an SDF of the input. The two non-normal eigenvectors of `H` projected onto the tangent plane are the principal curvature directions; the field is biased toward these via a soft alignment term:

`E_curv(F) = α · Σ_face ‖f_face × κ_principal(face)‖²`

α defaults to 0.3 in v3. Setting α = 0 falls back to pure smoothness (Knöppel-Crane).

We do not run a neural SDF in v3 P0 — for cost and dep reasons. We compute φ on a 128³ voxel grid via `mesh_to_sdf` style winding-number integration over the input mesh (pure scipy.spatial), then evaluate `H` by finite differences on the grid. This gives the same curvature signal without a learned model. P2 may upgrade to a neural SDF if curvature smoothness becomes the bottleneck.

### 2.3 Quantization — Bi-MDF

Following Heistermann/Warnett/Bommes *Min-Deviation-Flow in Bi-directed Graphs for T-Mesh Quantization* (ACM TOG 2023), we cast the integer-grid quantization step as a **min-cost flow problem on a bi-directed graph**:

* Nodes: T-mesh patches
* Edges: shared boundaries between patches
* Capacities: integer quad counts along each boundary
* Costs: deviation from target loop count

Solving this exactly gives the optimal integer quantization in 0.49% of the time Bommes 2009 MIQP takes, with 11% lower energy. The reference implementation `libSatsuma` is BSD-licensed; v3 P0 ports the core min-cost-flow logic to pure-Python scipy.sparse, ~600 LOC.

This is the single biggest performance lever in v3 over QuadWild.

### 2.4 Streamline extraction — Trivial connections

Following Crane/Desbrun/Schröder *Trivial Connections on Discrete Surfaces* (ACM TOG 2010), once the field is integrated to a globally consistent connection, integer streamlines are extracted by a greedy walk:

1. Pick a seed face.
2. For each of the four field directions, walk along the field, transferring direction via parallel transport at each edge crossing.
3. Halt at singularities or at integer parameter values.
4. Mark each integer crossing as a quad vertex.

Period-jump handling: when crossing an edge, the field on the next face is rotated by `R_ij` which is a multiple of 90°. The walker tracks the cumulative rotation so direction labels stay consistent.

### 2.5 Singularity index management — Poincaré-Hopf

A 4-RoSy field on a surface of Euler characteristic χ must satisfy

`Σ_singularities k_s = 4 · χ`

where `k_s` is the singularity's integer index (multiples of 1/4 in the 4-RoSy case). A 5-pole has index +1/4 (so χ-contribution = 1), a 3-pole has index −1/4.

v3 makes this **constraint-driven**: when the artist prescribes a patch (e.g. "5-pole here"), the solver gets a hard constraint on that face's singularity index. Poincaré-Hopf accounting verifies the field is consistent before quantization runs. If the prescribed singularities don't sum to 4χ, the solver lets the rest of the field absorb the difference automatically.

### 2.6 Locally-meshable validation

Following Brückler/Gupta/Mandad/Campen/Bommes *Locally Meshable Frame Fields* (ACM TOG 2023), a frame field that minimizes smoothness can still fail to integrate to a valid quad mesh: certain singularity-graph configurations have no integer-grid map.

v3 runs the local meshability check after the field solve and before quantization. If the field is non-meshable, we apply **singularity moves** — homotopy-preserving relocations of singularity pairs along edges — until the local configuration is meshable. This raises the success rate from ~60% (Bommes baseline) to >95% on stress meshes.

### 2.7 Symmetry — quotient surface

Following the *equivariant cross-field* approach for `Z₂` symmetric meshes: instead of solving on `M` and mirroring (Quadriflow's broken approach), solve on the **quotient surface** `M/Z₂`, then push forward.

Concretely: split the mesh at the symmetry plane, solve the field on one half with the boundary along the seam constrained to have field direction parallel or perpendicular to the seam tangent. The other half is the reflection. Singularities on the seam are constrained to come in pairs of compatible indices.

Net result: the centerline is guaranteed to be an edge loop, with no welding artifacts.

### 2.8 Semantic segmentation — P3-SAM (P2 feature)

Tencent Hunyuan's *P3-SAM* (arXiv 2509.06784) provides point-promptable 3D part segmentation. v3 P2 uses a downloaded P3-SAM checkpoint to obtain anatomical regions (head, torso, arms, legs, hands, fingers) without manual labeling. Each region maps to a **policy** in the rule database (see §5).

P0 ships without P3-SAM — semantic regions are then either user-painted weight groups (optional) or omitted entirely. The pipeline works without them.

---

## 3. Pipeline overview

```
INPUT  (any closed organic mesh, optionally with: sketches,
        no-pole masks, density paint, pinned regions, patch
        anchors)
   │
[A] PREP                normalize, transform, compute SDF voxel grid
[B] CURVATURE           principal directions from SDF Hessian
[C] FEATURES            sharp-edge detection, boundary extraction
[D] SEGMENT             (P2) P3-SAM or weight-group regions
[E] FIELD SOLVE         octahedral frames, smoothness + curvature
                        + feature + sketch + symmetry constraints
[F] VALIDATE            locally-meshable check; auto-repair if not
[G] SINGULARITIES       Poincaré-Hopf accounting; respect prescribed
[H] QUANTIZE            Bi-MDF min-cost-flow on T-mesh layout
[I] EXTRACT             streamline trace + quad snap
[J] PATCHES             stamp prescribed patches at anchors
[K] POLISH              motorcycle-graph cleanup, shrinkwrap, merge
   │
OUTPUT (clean quad mesh + optional UV chart layout + LOD chain)
```

Steps A–C are sub-second on 200k-tri inputs. The field solve (E) is the slowest step — ~3s on 200k-tri via sparse cholesky. Quantization (H) is fast thanks to Bi-MDF. Total: < 10s for full pipeline on a real sculpt.

For sub-second preview (P2), only steps H–K re-run when the artist scrubs a parameter; the field is cached.

---

## 4. Module layout

```
meliora_retopo/
  __init__.py            ← addon registration (unchanged from v2)
  constants.py           ← all thresholds + Bi-MDF + field params
  compat.py              ← unchanged from v2 (Blender 4.x/5.x shim)
  security.py            ← unchanged from v2 (path sandbox + schemas)
  logging_setup.py       ← unchanged from v2
  pipeline_state.py      ← unchanged from v2 (checkpoint serialization)

  # ─── NEW v3 core ───────────────────────────────────────────
  sdf.py                 ← voxel SDF via winding number + Hessian eval
  features.py            ← sharp-edge + boundary extraction
  field/
    __init__.py
    octahedral.py        ← octahedral variety projection (§2.1)
    connection.py        ← connection Laplacian assembly (§2.1)
    solver.py            ← generalized eigenvalue solve, scipy.sparse
    curvature.py         ← Hessian-based curvature alignment (§2.2)
    constraints.py       ← feature + sketch + pin + symmetry constraints
    meshability.py       ← Brückler validator + singularity repair (§2.6)
  quant/
    __init__.py
    tmesh.py             ← T-mesh patch layout from field
    bimdf.py             ← Bi-MDF min-cost-flow solver (§2.3)
  extract/
    __init__.py
    streamline.py        ← Crane-Desbrun-Schröder trace (§2.4)
    snap.py              ← integer-intersection quad emission
  symmetry/
    __init__.py
    quotient.py          ← quotient-surface solve (§2.7)
  segment/
    __init__.py
    rules.py             ← per-region pole/density policy DB
    p3sam.py             ← (P2) P3-SAM checkpoint runner
  patches/
    __init__.py
    library.py           ← patch descriptor loader (extended from v2)
    stamp.py             ← prescribed-singularity injection into field
    splice.py            ← topology splice for stamped patches

  # ─── v3 keeps from v2 ──────────────────────────────────────
  sampler.py             ← face sampling (used for curvature voting)
  coverage.py            ← still useful for occlusion-aware sketches

  ui/
    operators.py         ← all operators (rewritten for v3 pipeline)
    overlays.py          ← field viz + singularity dots + sketch lines
    panel.py             ← redesigned around stages A→K
    tools/               ← interactive sketch / pin / mask / patch tools
      sketch.py
      pin.py
      no_pole.py
      density_paint.py
      patch_anchor.py

  library/               ← patch + segmentation rule data
    patches/...
    rules/
      humanoid.json
      hard_surface.json
      generic.json
    p3sam/
      checkpoint.bin     ← (P2, downloaded on-demand)
```

Modules `field/`, `quant/`, `extract/`, `symmetry/`, `segment/`, `patches/` are subpackages because each is ~3–8 files with internal sub-modules; flat files become unreadable.

---

## 5. Anatomical rule database

Each rule describes *what topology a region should have*. Rules are JSON, validated by `security.py` schema rules.

### 5.1 Rule schema

```json
{
  "id": "humanoid.shoulder_cap",
  "applies_to": "shoulder",
  "density_multiplier": 1.4,
  "pole_policy": {
    "required": [
      {"index": 0.25, "name": "5-pole", "min_count": 1, "max_count": 1, "location": "cap_center"}
    ],
    "forbidden": [],
    "max_total": 2
  },
  "loop_policy": {
    "parity": "even",
    "min_loops_around": 8,
    "preferred_loops": 12
  },
  "alignment": {
    "primary": "deltoid_wrap",
    "secondary": "spine_to_arm"
  }
}
```

* `applies_to` matches a P3-SAM or weight-group region name.
* `density_multiplier` scales the local quad budget relative to the global average.
* `pole_policy.required` lists singularities the solver must place.
* `loop_policy.parity = "even"` is a hard constraint for symmetric / riggable parts.
* `alignment` are tag-named hints the field constraints layer interprets.

### 5.2 P0 rule set

v3 P0 ships rules for: `head`, `torso`, `arm_upper`, `arm_lower`, `hand`, `finger`, `leg_upper`, `leg_lower`, `foot`, `flat_panel`, `cylindrical_hardware`, `generic_organic`. ~250 lines total.

P0 without P3-SAM: rules trigger only if the artist has weight-painted a region with the matching name. P2 adds automatic region detection.

### 5.3 No-pole regions

The eyelid, mouth, finger interior, knee front, and elbow front are no-pole regions in the humanoid rule set. The solver treats `pole_policy.forbidden` as a **hard constraint on singularity index = 0** on every face inside that region — the field is locally constrained to be defect-free, which often pushes singularities outward to acceptable locations (shoulder, hip, behind ear, knee back).

---

## 6. Interaction model

v3 ships three classes of artist control. None are required; all are additive.

### 6.1 Sketches

The artist draws curves on the sculpt surface using a stroke tool (`meliora.sketch`). Each stroke becomes a **hard alignment constraint** in `field.constraints`: every face the stroke crosses gets its primary cross direction aligned to the stroke tangent. Strokes are stored on the addon's PropertyGroup as a list of (face_indices, tangents) and persist across pipeline reruns.

Comparison: ZRemesher guides — broken, often ignored. v3 strokes are *hard* constraints in the convex energy; they cannot be ignored.

### 6.2 Pins

The artist marks a vertex, edge, loop, or quad region as **pinned**. Pinned regions are locked: the solver fixes their field direction (and downstream, their quad assignments) and re-solves only the unpinned remainder.

This enables iterative refinement: "this shoulder is correct, now redo the chest."

### 6.3 Masks

Three mask types:

* `no_pole_mask` — paint where poles are forbidden. Field is constrained singularity-index = 0 on painted faces.
* `density_mask` — paint per-region quad density gradient. Quad budget per face = `global_budget * (1 + density_paint_weight)`.
* `region_mask` — paint named regions for the rule DB without using P3-SAM.

All three are stored as Blender vertex groups (so they save with the .blend), with reserved name prefixes `MEL_NOPOLE_`, `MEL_DENSITY_`, `MEL_REGION_<name>`.

### 6.4 Patch anchors (opt-in patches)

The artist clicks a point on the sculpt with `meliora.place_anchor`, picks a patch from a popup (5-pole, 3-pole, hard-edge corner, panel-line transition, etc.). The anchor becomes a **prescribed singularity** in the field solve.

This replaces v2's "templates everywhere or nothing" with "patches as targeted refinements". An artist who wants a clean 5-pole at the shoulder clicks once; the solver respects it.

### 6.5 Live preview

The N-panel has a **Live Preview** toggle. When on, parameter changes (quad count, smoothness weight, curvature weight, density mask edits) re-run only the cheap stages (G–K), reusing the cached field. Sub-second feedback on a 200k-tri input.

Toggle off for big sculpts where even cached preview is too slow.

---

## 7. Module specifications

### 7.1 `sdf.py`

```python
def build_sdf_grid(obj, resolution: int = 128) -> SDFGrid:
    """Compute a signed distance field on a regular voxel grid.

    Uses fast winding number (Barill et al. 2018) for inside/outside
    determination; the signed distance is the unsigned distance to the
    nearest surface point, sign-flipped where winding < 0.5.

    Returns SDFGrid with .values (R×R×R float32), .origin, .spacing.
    """

def evaluate_hessian(grid: SDFGrid, points: np.ndarray) -> np.ndarray:
    """Return 3×3 Hessian matrices at given world-space points by
    central finite differences on the grid. Shape: (N, 3, 3)."""

def principal_curvature_dirs(grid, points, tangent_planes) -> np.ndarray:
    """For each point, project H onto the tangent plane, return the
    two eigenvectors corresponding to non-zero curvatures. Shape:
    (N, 2, 3)."""
```

Performance: 128³ grid takes ~1s on a 200k-tri mesh via vectorized winding number.

### 7.2 `field/octahedral.py`

```python
def project_to_octahedral_variety(f9: np.ndarray) -> np.ndarray:
    """Project a 9-vector onto the octahedral variety V₄ ⊂ S⁸.

    Uses the closed-form projection from Palmer/Bommes/Solomon §4.2:
    spherical harmonics rotation that aligns the principal axis of
    the input with the closest octahedral orientation, then snap.

    Shape: (F, 9) → (F, 9)."""

def variety_basis_at(normal: np.ndarray) -> np.ndarray:
    """Return the 9-dim → 2-dim parametrization of V₄ at a tangent
    plane perpendicular to ``normal``. Used to constrain the per-face
    field to the tangent plane during solve."""
```

### 7.3 `field/connection.py`

```python
def build_connection_laplacian(mesh) -> scipy.sparse.csr_matrix:
    """Build the connection Laplacian L_∇ for the 4-RoSy line bundle.

    Off-diagonal entry (i,j) for adjacent faces i and j:
        L_∇[i,j] = -w_ij · e^{4i·angle(R_ij)}
    where w_ij is the cotangent weight and angle(R_ij) is the parallel
    transport angle between face frames.

    The smallest eigenvector of this matrix (in the unit-norm
    constraint) is the globally optimal direction field (Knöppel-
    Crane-Pinkall 2013 eq. 14).

    Returned as a real (2F, 2F) matrix encoding complex (F, F)."""
```

### 7.4 `field/solver.py`

```python
def solve_field(mesh, constraints: FieldConstraints,
                weights: FieldWeights) -> FieldSolution:
    """Solve the octahedral-frame cross-field with all constraints.

    Pipeline:
      1. Build connection Laplacian (§7.3).
      2. Add curvature alignment energy (§7.2 + §2.2).
      3. Inject feature constraints as quadratic penalties pinned
         to sharp-edge directions; sketch and pin constraints same way.
      4. Solve smallest generalized eigenvalue problem via
         scipy.sparse.linalg.eigsh in shift-invert mode.
      5. Project per-face vectors to V₄ (Palmer §4.2).

    Returns FieldSolution(per_face_direction, singularity_map,
    energy_per_face)."""
```

Time complexity: O(F log F) per eigsh iteration with shift-invert; ~3s on F=400k.

### 7.5 `field/meshability.py`

```python
def is_locally_meshable(field, mesh) -> tuple[bool, list[Defect]]:
    """Brückler et al. 2023 local meshability check.

    Returns False + a list of singularity-graph defects (e.g.,
    two adjacent +1/4 singularities forming an unintegrable pair).

    Each Defect has: face_indices, defect_type, suggested_move."""

def repair_meshability(field, mesh, defects) -> FieldSolution:
    """Apply singularity moves (homotopy-preserving relocations) to
    resolve the listed defects. Each move pushes a singularity along
    an edge to merge with or annihilate against a neighbor."""
```

### 7.6 `quant/tmesh.py`

```python
def extract_tmesh_layout(field, mesh) -> TMeshGraph:
    """Trace the field to produce a coarse polygonal patch layout
    with T-junctions allowed during the integer assignment phase
    (eliminated afterward).

    Each patch is bounded by streamlines; the layout graph encodes
    patches as nodes and shared streamlines as edges."""
```

### 7.7 `quant/bimdf.py`

```python
def quantize(tmesh: TMeshGraph, target_quads: int,
             density_weights: np.ndarray) -> Quantization:
    """Bi-MDF min-cost flow on the T-mesh dual graph.

    Builds the bi-directed graph: each shared boundary contributes
    two directed edges (one per orientation) with cost = squared
    deviation from target loop count weighted by density_weights.

    Solves min-cost-flow via scipy.sparse.csgraph.min_cost_flow
    (added in scipy 1.15) — or a custom successive-shortest-path
    implementation, ~400 LOC, if Blender's scipy is older.

    Returns Quantization(edge_counts_per_patch_boundary,
    final_quad_total, residual_energy)."""
```

Exact target_quads enforcement: add a balance constraint to the graph forcing the sum of edge counts to equal the target.

### 7.8 `extract/streamline.py`

```python
def extract_streamlines(field, quantization, mesh) -> list[Streamline]:
    """Trace integer streamlines from the quantized field.

    Greedy walk from seed faces in the four field directions,
    crossing edges via parallel transport, halting at singularities,
    boundaries, or integer parameter values.

    Crane-Desbrun-Schröder 2010 §6 trivial connection formulation."""
```

### 7.9 `extract/snap.py`

```python
def build_quad_mesh(streamlines: list[Streamline]) -> bpy.types.Mesh:
    """Snap streamline intersections to quad corners; emit faces.

    Each intersection of two perpendicular streamlines is a vertex;
    each cell bounded by 4 streamline segments is a quad. Boundary
    quads handled by special-casing open streamlines."""
```

### 7.10 `symmetry/quotient.py`

```python
def detect_symmetry(mesh, tolerance: float = 0.001) -> SymmetryPlane | None:
    """PCA-based symmetry plane detection. Returns the plane equation
    (normal, offset) if the mesh is approximately symmetric, None
    otherwise."""

def solve_on_quotient(mesh, plane, ...) -> FieldSolution:
    """Split mesh into the half on the positive side of the plane;
    solve field there with seam-face directions constrained to be
    parallel or perpendicular to the seam tangent; mirror to the
    other half."""
```

### 7.11 `patches/stamp.py`

```python
def stamp_prescribed_singularities(field, anchors, library) -> FieldSolution:
    """For each anchor (face + patch descriptor), inject the patch's
    singularity index as a hard constraint on that face.

    Then re-solve the field (or use a low-rank update if anchors are
    sparse). Poincaré-Hopf accounting verifies the global sum is
    still 4·χ; if not, the unconstrained singularities adjust."""

def splice_patches_into_quads(quad_mesh, anchors, library) -> bpy.types.Mesh:
    """Replace the local quads around each anchor with the patch
    geometry, boundary-matched to the surrounding streamline counts.

    Boundary mismatch is impossible at this point because the patch
    contributes its required singularity into the field solve, which
    drives the surrounding loop count to match."""
```

This is the key v3 innovation that resolves v2's seam-graph fragility: by the time we stamp a patch, the surrounding mesh is *already designed* to receive it.

### 7.12 `segment/rules.py`

```python
def load_rules(rule_dir: str) -> RulesDB:
    """Load JSON rule files via security.safe_load_json,
    validate against rule schema, build a region-name → policy map."""

def apply_rules(field_constraints, rules, regions) -> FieldConstraints:
    """For each labeled region: add pole_policy.required as
    prescribed singularities, pole_policy.forbidden as no-pole
    constraints, density_multiplier as a per-face density weight,
    alignment as field-direction hints."""
```

---

## 8. UI design

### 8.1 N-panel layout

```
[ Meliora Retopo v3 ]

   Sculpt:    [TestSculpt ▾] ✚
   Target:    [ 3000 quads          ]   ┌─ ⏱  Live Preview ─┐
   Symmetry:  [ Auto detect      ▾ ]   │  [✓] On            │
                                          └────────────────────┘

  ████████████████████ Field
  ╶── Curvature Weight       [ 0.30 ▬▬▬▬▬█▬▬▬▬▬ ]
  ╶── Smoothness Weight      [ 1.00 ▬▬▬▬▬▬▬▬▬▬█ ]
  ╶── Feature Snap           [ 0.85 ▬▬▬▬▬▬▬▬█▬▬ ]

  ████████████████████ Topology
  ╶── Pole Budget            [ 16 ]
  ╶── Allow 3-poles          [✓]
  ╶── Allow 5-poles          [✓]
  ╶── No 6+ poles            [✓]

  ████████████████████ Regions
  ╶── [ Detect Regions (P3-SAM) ]  ← P2 feature
  ╶── humanoid · 9 regions detected
  ╶── [ Edit Rules ]

  ████████████████████ Artist Control
  ╶── [ ✎  Sketch loop ]    active: 3 strokes
  ╶── [ 📌 Pin region ]     active: 12 quads pinned
  ╶── [ 🚫 No-pole paint ]  active: 1 region
  ╶── [ 🎯 Place anchor ]   active: 2 anchors

  ╶── [ ⚡ Auto-Retopo  ]   ← big primary button
  ╶── [ Refine selection ]  ← partial re-solve
```

### 8.2 Viewport overlays

* **Cross-field arrows** — toggle: show per-face field direction as small line segments.
* **Singularity dots** — colored by index (green +1/4, red −1/4, blue prescribed).
* **Density heatmap** — gradient overlay showing the local quad budget.
* **Streamline preview** — semi-transparent guide lines, updated live during scrub.
* **Diagnostic markers** — red ✖ at non-meshable defects, with click-to-explain popup.

### 8.3 Workflow

The artist's normal workflow:

```
1. Pick sculpt → Auto-Retopo → done. (95% of cases)

2. Result has poles in wrong place →
   2a. Paint no-pole zone over the offending region.
   2b. Click Auto-Retopo again — solver respects the mask.

3. Want a specific 5-pole at shoulder →
   3a. Place anchor on shoulder cap, pick "5-pole".
   3b. Click Auto-Retopo — anchor becomes prescribed singularity.

4. Want a loop along the spine →
   4a. Sketch loop, draw stroke along the spine.
   4b. Click Auto-Retopo — stroke becomes hard alignment constraint.

5. Want to refine one region →
   5a. Select the quads, click Pin region.
   5b. Edit a parameter, click Refine selection — only unpinned re-solves.
```

No vertex group painting required at any step. Density paint and region paint are *optional refinements*, not prerequisites.

---

## 9. Performance targets

Measured on a 200k-tri humanoid sculpt (Ryzen 7 / 16 GB RAM, Blender 5.1 / Python 3.13).

| Stage | P0 target | Mechanism |
| --- | ---: | --- |
| SDF + Hessian | 0.8s | 128³ grid, vectorized winding number |
| Field solve | 3.0s | sparse eigsh shift-invert, F=400k |
| Meshability check + repair | 0.3s | local checks per singularity |
| Quantization (Bi-MDF) | 0.6s | min-cost-flow, scipy.sparse |
| Streamline extract | 0.8s | greedy walk |
| Quad snap + emit | 0.4s | numpy + bmesh batch |
| Polish | 0.4s | shrinkwrap + merge |
| **Total (full pipeline)** | **< 6.5s** | — |
| **Live preview (cached field)** | **< 1.0s** | only H–K re-run |

For comparison: Quadriflow on the same input takes 25–90s depending on density; QuadRemesher (Bommes-derived) ~15s. We target a **4–10× speedup** with **equal or better quality**.

---

## 10. Build phases

### 10.1 P0 — Core auto-retopo (4 weeks)

The thing that has to work for the addon to ship.

| Order | Module | Notes |
| --- | --- | --- |
| 1 | `sdf.py` | winding number + Hessian. ~250 LOC. |
| 2 | `field/octahedral.py` | variety projection. ~150 LOC. |
| 3 | `field/connection.py` | Laplacian assembly. ~200 LOC. |
| 4 | `field/solver.py` | full solve. ~300 LOC. |
| 5 | `features.py` | sharp edges + boundaries. ~150 LOC. |
| 6 | `field/curvature.py` + `field/constraints.py` | ~300 LOC combined. |
| 7 | `field/meshability.py` | validator + repair. ~400 LOC. |
| 8 | `quant/tmesh.py` + `quant/bimdf.py` | ~700 LOC combined. |
| 9 | `extract/streamline.py` + `extract/snap.py` | ~500 LOC combined. |
| 10 | `symmetry/quotient.py` | optional in P0, important for quality. ~250 LOC. |
| 11 | New `operators.py` + `panel.py` | rewrite for v3 stages. ~600 LOC. |
| 12 | Unit tests for each math module. | scipy.sparse-friendly, no Blender deps. |

P0 ships **one-click auto-retopo with working symmetry and no per-region anything**.

### 10.2 P1 — Artist control (3 weeks)

| Order | Module | Notes |
| --- | --- | --- |
| 1 | `ui/tools/sketch.py` | stroke tool + storage. ~200 LOC. |
| 2 | `ui/tools/pin.py` | pin/unpin operators + lock store. ~150 LOC. |
| 3 | `ui/tools/no_pole.py` | weight-paint integration. ~120 LOC. |
| 4 | `ui/tools/density_paint.py` | density gradient overlay + paint. ~150 LOC. |
| 5 | Field constraints expansion | wire sketches/pins/masks into solver. ~150 LOC. |
| 6 | Live preview infrastructure | field caching + partial re-solve. ~250 LOC. |
| 7 | `ui/overlays.py` | field arrows, singularity dots, density heatmap. ~300 LOC. |

P1 ships **sketches, pins, masks, live preview**. The four UX wishes from artist forums.

### 10.3 P2 — Anatomical (3 weeks)

| Order | Module | Notes |
| --- | --- | --- |
| 1 | `segment/rules.py` + rule files | ~400 LOC + ~250 LOC JSON. |
| 2 | `patches/stamp.py` + `patches/splice.py` | prescribed singularities + boundary-matched splice. ~600 LOC. |
| 3 | `ui/tools/patch_anchor.py` | click-to-place anchor tool. ~180 LOC. |
| 4 | Patch library expansion | proper humanoid patches + descriptors. content work, not code. |
| 5 | `segment/p3sam.py` | (stretch) P3-SAM runner. ~250 LOC + checkpoint download. |

P2 ships **anatomical patches, rule database, optional P3-SAM segmentation**.

---

## 11. What we keep from v2

* `constants.py` (some constants reused, many added)
* `security.py` (sandboxing + schema for new descriptor types)
* `logging_setup.py` (unchanged)
* `compat.py` (unchanged)
* `pipeline_state.py` (extended for cached field)
* `sampler.py` + `coverage.py` (no longer required but useful for the curvature alignment fallback and for sketch occlusion tests)
* `field.py` v2 → split into `field/` subpackage; existing parallel-transport-frame and curvature-direction code is reused for the constraint extraction layer
* UI shell (panel structure, operator registration, register/unregister flow)

v3 is not a rewrite from scratch — it's a refactor + extension of the field math into a primary role, with templates demoted to optional prescribed-singularity anchors.

---

## 12. What we drop from v2

* The `name → geometry → primitive` template cascade (`manifest.py`). Replaced by the field solve + optional patch anchors.
* `medial.py` (medial axis + transport frames) — partially reused inside the field solver but the standalone module goes away.
* `deformer.py` (curve deform + template placement) — patches are now stamped into a quad mesh, not curve-deformed.
* `seam.py` + `patch_solver.py` (seam graph + BFS) — replaced by Bi-MDF quantization, which assigns boundary edge counts globally and consistently in one solve.
* `stitcher.py` (join + finalize) — superseded by `extract/snap.py` which emits the joined mesh directly.

The patch library survives as a *singularity-aware* descriptor catalog, but the BFS chain-solver disappears entirely.

---

## 13. Citations

Every algorithm in v3 has a published source. Implementation comments cite equation numbers.

| Algorithm | Paper | Year | DOI / arXiv |
| --- | --- | --- | --- |
| Globally optimal direction field | Knöppel, Crane, Pinkall *GO Direction Fields* | 2013 | 10.1145/2461912.2462005 |
| Octahedral frames | Palmer, Bommes, Solomon | 2020 | arXiv:2007.09740 |
| NeurCross curvature via SDF Hessian | Dong et al. | 2025 | arXiv:2405.13745 |
| Bi-MDF quantization | Heistermann, Warnett, Bommes | 2023 | 10.1145/3592437 |
| Trivial connections + streamlines | Crane, Desbrun, Schröder | 2010 | 10.1145/1730804.1730820 |
| Locally meshable frame fields | Brückler, Gupta, Mandad, Campen, Bommes | 2023 | 10.1145/3592457 |
| Mixed-integer quad meshing (reference baseline) | Bommes, Zimmer, Kobbelt | 2009 | 10.1145/1576246.1531383 |
| QuadWild | Pietroni, Nuvoli, Alderighi, Cignoni, Tarini | 2021 | 10.1145/3450626.3459941 |
| P3-SAM semantic segmentation | Tencent Hunyuan team | 2025 | arXiv:2509.06784 |
| Generalized motorcycle graph | Pietroni et al. | 2018 | 10.1145/3231578 |
| Fast winding number for SDF | Barill, Dickson, Schmidt, Levin, Jacobson | 2018 | 10.1145/3197517.3201337 |

---

## 14. Why this beats the field

Concrete claims, with mechanism:

* **vs ZRemesher** — guides are hard constraints in our convex energy, not heuristic hints. Polypaint density translates to per-region density weights that *actually* multiply the per-face quad budget; the artist gets `1.4× density` because the Bi-MDF solver receives `1.4×` as a weight, not as a hope.
* **vs QuadRemesher** — exact quad count is a constraint in Bi-MDF, not a target. Marked features become hard alignment constraints in the field solver. ~10× faster on the same input.
* **vs Quadriflow** — proper Z₂ symmetry via quotient-surface solve, not mirror-and-weld. No hangs (every solver step is bounded). Sub-second preview after the first field solve.
* **vs Instant Meshes** — per-region density via paint that the Bi-MDF respects. Anatomical pole placement via the rule DB. Sharp-edge survival via octahedral feature constraints.
* **vs RetopoFlow** — fully automatic; the artist's job is to refine, not to draw every quad. Iterative refine-and-pin workflow with sub-second feedback.

---

## 15. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Field solver doesn't scale to 1M+ tri inputs | Decimate to ~200k tri for the solve, project quads back onto original. Already standard practice. |
| Bi-MDF reference impl too complex to port | Fall back to a successive-shortest-path MCMF (~400 LOC) for P0; port libSatsuma optimizations in P2. |
| P3-SAM checkpoint too large to bundle | Download-on-demand from the addon's first-run dialog. Validate hash. ~600 MB. |
| Octahedral variety projection is numerically tricky | Palmer's reference Mathematica code is public; port + test against their examples. ~200 LOC of careful spherical-harmonics math. |
| Curvature alignment fights smoothness on noisy meshes | Curvature weight α defaults to 0.3 — reduce to 0 for very noisy inputs. UI exposes the slider. |
| Singularity repair can loop forever | Cap repair iterations at 16; if non-meshable after that, flag the region to the artist with a "manual fix needed" diagnostic. |
| Symmetry detection false-positives on near-symmetric meshes | Default to "off"; artist toggles symmetry on explicitly. PCA detection runs as a suggestion, not auto-apply. |

---

## 16. Open questions for the artist (you)

Before implementation, three things to confirm:

1. **Target quad count** — should the default be derived from input bbox volume, input poly count, or always require explicit user input? Recommendation: derived from bbox volume (default ~1500 quads on a 2m-tall character), explicit override available.
2. **Symmetry detection on by default** — recommendation: **off by default**, on-click to detect-and-confirm. Auto symmetry has bitten artists on stylized characters where one limb is intentionally different.
3. **P0 ships without P3-SAM and without rule database?** Recommendation: yes. P0 = pure field + Bi-MDF + symmetry; P1 adds artist control; P2 adds anatomical. This means the first usable version of v3 lands in ~4 weeks and beats Quadriflow on its own merits, with anatomical poles + rule database as a phase-2 enhancement.

---

## 17. Closing

v3 is one mathematical model — the octahedral cross-field with prescribed-singularity constraints, quantized via Bi-MDF, and extracted via streamlines — that subsumes both the field and the patch responsibilities of v2. The patches don't fight the field; they become a special kind of field constraint.

The end-state is an addon that, on a 200k-tri humanoid sculpt:

1. Produces a clean retopo in under 7 seconds with zero artist input.
2. Lets the artist sketch a loop and get it. Lets them place a 5-pole and get it. Lets them paint a density gradient and get it.
3. Doesn't break symmetry, doesn't lose fingers, doesn't put poles in mouths, doesn't ignore sharp edges.

That's the bar. Every section of this spec, every algorithm, every UI affordance, exists to clear it.
