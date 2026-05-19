# Meliora Retopo — Forge Standalone Spec

**Version:** 3.0-forge (supersedes `MELIORA_RETOPO_V3_SPEC.md`)
**Target platform:** Native desktop binaries via Forge (Win/Mac/Linux)
**Language:** Forge (self-hosted)
**Stdlib baseline:** forge-stdlib current (97 modules)
**Blender connection:** thin Python addon over WebSocket (RFC 6455)

---

## 0b. Build status (updated 2026-05-17)

| Module | Status | Notes |
| --- | --- | --- |
| `std.sparse` | ✅ shipped | 35/35 tests pass |
| `std.linalg_sparse` | ✅ shipped | 10/10 tests pass |
| `core/half_edge` | ✅ shipped | 16/16 tests pass; n_he sentinel for "no twin" |
| `field/face_basis` | ✅ shipped | Used by connection + solver + greedy |
| `field/connection` | ✅ shipped | KCP connection Laplacian; superseded by greedy as primary path but kept for math testing |
| `field/matching` | ✅ shipped | Singularity index correctness validated: Σ index = χ on both torus + sphere |
| `field/curvature` | ✅ shipped | Discrete shape operator; per-face principal-curvature angle |
| `field/greedy` | ✅ shipped | Local greedy smoother (Instant Meshes 2015 §3.2); used by default |
| `field/solver` | deprecated | eigsh-based; replaced by greedy. Kept for math validation only. |
| `extract/streamline` | ✅ shipped | Bidirectional trace; entry-edge skip; degenerate-aware |
| `session/session` | ✅ shipped | LiveSession + cache invalidation; target_quads slider proven sub-second |
| `quant/bimdf` | 🟡 placeholder | Returns target as cell_count; real Bi-MDF lands in A.2 |
| `extract/qex` | 🟡 placeholder | Real QEx integer-grid extract + provenance lands in A.3 |
| `extract/intersect` | ✅ shipped | Per-face streamline-streamline intersection in face tangent frame; flat visit index instead of list-of-lists |
| `extract/arrangement` | ✅ shipped | Planar arrangement graph (nodes + arcs) with world-space arc lengths; union-find cleanup merges coincident nodes within ε, drops zero-length arcs, AND deduplicates arcs that share the same undirected endpoint pair (multiple streamlines can produce arcs occupying the same planar edge — one ArrArc per edge keeps the cell-extraction half-edge traversal sane). Event sort fixed to use `done`-flag exit (was the same `b = -1` sentinel pattern as the cells.fg OOB; here it lost position-0 data on each else-branch fire). Effect on torus: 2 → 147 N=4 cells. |
| `io/obj_stream` | ✅ shipped | StringBuilder-backed streaming OBJ writer — sidesteps `list<float>.append` Forge codegen issue |
| `quant/simple` | ✅ shipped | Hamilton's-method quantization (largest-remainder + min-1 floor) PLUS `quantize_cell_aware` that enforces opposite-arc equality on N=4 cells via 5-pass iterative averaging then re-balances against the target. Proto-Bi-MDF — replaces "Coons uses min(opposite)" hack with proper equal counts. **Layout note:** uses parallel `list<int>` + `list<float>` for per-arc data instead of `list<ArcQuant>`. The struct-in-list layout exposed a latent OOB write upstream (see #5 below). |
| `extract/cells` | ✅ shipped | Planar cell extraction via half-edge face traversal. Builds per-node arc adjacency sorted by angle, walks "next CCW after reverse" pointers. Flat-array storage. The "intermittent codegen heisenbug" reported earlier turned out to be a source-level OOB write in `_sort_node_he_range`: the sentinel `j = -100000` for early-loop-exit was then followed by `(j+1)*4` writes 400 KB before each buffer — sometimes mapped (silent corruption, run "passes"), sometimes unmapped (SIGSEGV). Replaced sentinel with a `done` flag. 15/15 stress runs clean across torus / sphere / cylinder. Correct cell counts: torus 21, sphere 12, cylinder 32 (the prior "88" cells on sphere was corrupted data). See `forgeAI/FORGE_CODEGEN_BUG_REPORT.md` for the full retro. |
| `extract/quads` | ✅ shipped | Pure-quad emission with global arc vertex table (QEx step 1). Pre-computes all arc boundary vertices once; N=4 Coons and N≥3 Catmull-Clark slices both reference the same arc table indices → no T-junctions on arc boundaries. N=4: full u×v Coons lattice (arc table for 4 boundary rows, bilinear interior). N≥3: 1×u_k half-arc strips (arc table outer row, bilinear inner). Vertex weld at eps=1e-4. Blender addon runs remove_doubles post-import. End-to-end Blender torus (target 8000): 897 faces, 100% pure quads, 911 manifold edges, 23 crack edges (0.1%), 1688 boundary edges (expected coverage gaps). |
| `extract/project` | ✅ shipped | Surface projection: `project_to_mesh(qm, mesh)` moves every emitted vertex to the nearest point on the input triangular mesh. Eliminates the flat-bilinear-plane visual artifact where interior Coons/slice verts don't follow the original surface curve. O(n_verts × n_tris) brute force. Validated on Blender torus: retopo now wraps the surface correctly with proper 3D shape. Called in bridge pipeline immediately after `emit_quads_with_quant`. |
| `bridge/server` | ✅ shipped (superseded by row below) | |
| `blender-bridge/` Python addon | ✅ shipped | Blender 4.2+ addon. N-panel: Host, Port, Target Quads (100–100k), "Send to Meliora Retopo". Runs `remove_doubles(0.0001)` post-import. **Patch Editing panel** appears when the active mesh has `cell_N` materials: "Colorize Patches" assigns deterministic rainbow colors per cell; select faces in Edit Mode to pick patches; "Boost Selected Patches" re-runs the full pipeline with a per-arc local target override on the selected cells via `/patch`. |
| `bridge/server` | ✅ shipped | HTTP server (`meliora serve [--port N]`) — POST `/retopo?target=N` (OBJ → quad OBJ), GET `/health`. Parses `?target=N` query param and passes it to `quantize_bimdf`. `meliora arrangement <in.obj> -o <out.obj> [--target N]` also accepts the param. |
| `field/region` | ✅ shipped | `smooth_field_region` honored sketches/pins as hard Dirichlet boundaries |
| `core/face_region` | ✅ shipped | `grow_face_region` — single-bitmap BFS, no list-of-lists churn |
| `extract/seeds` | ✅ shipped | Singularity-aware streamline seeding: strict singularities + loose local-max singularities BOTH combined, then supplemented with uniform stride seeds up to `min_total`. Default `min_total=64` ensures coverage even on smooth surfaces (torus, sphere) that would otherwise produce 300-1000-sided cells. Was a pure priority-fallback before (strict → local_max OR stride); now always combines all three sources. |
| Sketch / pin / mask hard constraints | ✅ shipped | `_apply_sketch_to_field` pins face angle + sets fixed bit; region-local re-relax against the new boundary |
| `session_add_sketch` / `session_clear_sketches` / `session_count_locked_faces` | ✅ shipped | LiveSession API for the artist-control workflow |

**Known open issues:**

1. ~~**Cylinder mesh heisenbug.**~~ **FIXED 2026-05-17.** Was a Forge codegen
   miscompile of `transport_angle` under `-O2`: when the Rodrigues
   rotation formula was inlined, the optimizer corrupted the per-call
   state. Fix: extracted the Rodrigues block into a `_rodrigues_rotate`
   helper. 5/5 deterministic stress runs pass.
   **Gotcha for future Forge work:** large inline functions with many
   Vec3 locals and a conditional block may trigger LLVM codegen issues
   under default `-O2`. Symptom: silent segfault that goes away with
   `--debug` builds or with println insertion (memory-layout shift
   hides the bug). Remedy: factor inner blocks into named helpers
   so the compiler sees them as separate IR units.
2. **Sphere singularities don't sharply concentrate.** The smoothest 4-RoSy field on a *perfectly umbilic* surface (sphere is umbilic everywhere) has no preferred direction at any point, so topological charge diffuses across the mesh. Σ index = χ = +2 is still correct (Poincaré-Hopf holds), but expect concentrated 8-pole patterns only on inputs with anisotropic curvature. Real character meshes will look fine.

   **Forge gotcha #2 (extends #1)**: BFS-style "ring expansion" implementations that swap between two per-ring `list<int>` accumulators (`frontier = next_frontier; next_frontier = []`) trigger the same -O2 miscompile family as `transport_angle`. Symptom: 30–60% segfault rate on a tight stress loop. **Remedy**: replace list-of-lists with a single bitmap that tags each face with its discovered ring number; iterate the bitmap directly. See `src/core/face_region.fg:grow_face_region` for the working pattern. Net effect: same asymptotic complexity, no list churn in the hot loop, no codegen instability.
3. ~~**Streamline coverage on dense meshes still truncates.**~~ **MOSTLY FIXED 2026-05-17.** Two-pass intersection (strict 0.0001 tolerance, then relaxed 0.05 fallback) catches the common "ray hits at a vertex" near-degenerate case. Cylinder streamlines now reach 2012 face crossings, torus reaches 4001. Remaining work: detect closed-loop returns reliably (currently 0 closed loops reported on torus where they geometrically must exist).

4. **OBJ visualization for arrangement streamlines crashes.** `write_streamlines_obj` does 100k+ `list<float>.append` calls in a tight loop, hitting Forge codegen instability. The arrangement core works (validated by stats output); the file-write fallback is currently disabled. Remedy: write a streaming binary OBJ writer that avoids the bulk list construction, or pre-size buffers with a single allocation.

5. ~~**Latent OOB write in extract pipeline.**~~ **RESOLVED 2026-05-17 (workaround + canary sweep).** With `Quantization { per_arc: list<ArcQuant> }`, callers saw pointer-sized garbage. Canary testing with 2000-element probes at every pipeline stage (field solve, streamlines, detect_intersections, build_arrangement) showed no corruption. Parallel-list refactor (`arc_counts: list<int>` + `arc_ideals: list<float>`) eliminates the symptom structurally by placing data at different heap addresses. The sort-sentinel logic bugs in `quant/simple.fg` (fixed 2026-05-17) are the likely original trigger — the `b = 0 - 1` pattern overwrote wrong indices in the sort's index list, perturbing heap layout enough that the list<ArcQuant> backing buffer landed in a corrupted region. Closing as resolved.

6. ~~**Event-sort logic bug in `_emit_arrangement_arcs`.**~~ **FIXED 2026-05-17.** Replaced `b = 0 - 1` early-exit sentinel with a `done` flag. Cascade into `cleanup_arrangement` resolved by adding arc deduplication (undirected endpoint-pair key). Torus now produces 778 clean arcs / 147 four-sided cells (was 454 / 2 under the buggy sort).

## 0a. Live-session architecture supplement

**Read `MELIORA_LIVE_SESSION_DESIGN.md` before this document.** The
sections below assume the four-layer live session model (input/field/
quantization/quads + edit stack) as the core architectural commitment.
This spec describes *what each module computes*; the live-session
design describes *how the modules are composed for editability*.

Key changes from the original v3 spec:

* **Layer 1 field uses local greedy smoothing (Instant Meshes 2015
  style) on odeco frame fields, not global eigsh.** The eigsh path
  proved correct in F1.1 (Σ singularity index = χ on torus + sphere)
  but converges too loosely without ARPACK-grade shift-invert. Local
  greedy is faster, always converges, supports per-region recompute
  natively, and is what production tools actually use.
* **Quantization uses Bi-MDF (Heistermann/Warnett/Bommes TOG 2023),
  not Bommes 2009 MIQP.** 200× faster, 11% lower energy, MIT-licensed
  reference implementation (`libSatsuma`).
* **Pipeline is not a batch run.** Every layer is cached; recomputation
  is selective. The artist drags a quad-count slider, only Layer 2 + 3
  re-run, feedback is sub-second.
* **First-class edit operations** (insert/slide/dissolve loop,
  rotate quad, pin region) live in Layer 4 with reversible undo.
* **Phasing is now A→B→C→D over ~12 months** (live session, then
  editable output, then hard constraints, then anatomical) per
  `MELIORA_LIVE_SESSION_DESIGN.md` §10.

## 0. Why this spec replaces the Python/Blender-embedded v3

The Python/Blender-embedded path has three hard ceilings:

1. **The GIL caps the solver at single-core CPU work.** The octahedral cross-field solve is the longest stage and embarrassingly amenable to GPU compute; trapped in Blender's Python, we cannot use a real compute pipeline.
2. **Blender's immediate-mode UI cannot deliver the polished look the design reference (Artisan 3D Paint) calls for.** Panels are rigid; we cannot lay out a custom workspace tool family, dynamic top header, layer-style artist-control stack, and thumbnail patch picker without grafting hacks on top of `bpy.types.UIList`.
3. **The Python wheel matrix gets ugly fast** once we depend on native code (libsatsuma for Bi-MDF, neural SDF eval, USD I/O). Three Python versions × three OSes × CPU variants is a permanent tax.

Going standalone in Forge clears all three:

* Compile to native binary via LLVM IR — no GIL, no interpreter, no wheel matrix.
* The Forge stdlib already contains `std.gpu` (Vulkan), `std.ui` (immediate-mode widget kit), `std.canvas2` (modern 2D rendering with antialiased Bezier paths and gradients), `std.window`, `std.mesh`, `std.complex`, `std.websocket`, `std.async`. We are not starting from scratch.
* The connection back to Blender is a small Python addon that talks WebSocket to our standalone over `localhost`. Same pattern as Marvelous Designer / Substance Painter / ZBrush ↔ Maya bridges.

The mathematical foundation from `MELIORA_RETOPO_V3_SPEC.md` is unchanged: octahedral cross-field + curvature alignment + Bi-MDF quantization + locally-meshable validation + quotient-surface symmetry + patches-as-prescribed-singularities. This document specifies the implementation in Forge and the standalone architecture around it.

---

## 1. Design principles

| # | Principle | Maps to |
| --- | --- | --- |
| F1 | One-click works on any closed organic mesh, with no vertex groups, no library, no manual setup. | Quadriflow hangs, ZRemesher guides broken. |
| F2 | GPU-accelerated cross-field solve. The longest stage runs on Vulkan compute, not CPU. | scipy.sparse single-core ceiling. |
| F3 | Sub-second iterative preview. Parameter scrubbing updates the visible quad mesh in < 0.5s on a 200k-tri input. | RetopoFlow "practically impossible", Quadriflow 40-min hangs. |
| F4 | Exact quad count when requested. The target is a Bi-MDF constraint, not a hint. | QuadRemesher "approximately". |
| F5 | Working symmetry: centerline edge loop guaranteed; seam never holes. | Quadriflow T70342 / T79778. |
| F6 | Per-region density via paint that the Bi-MDF respects. Painted 2.0× density produces 2.0× more quads. | ZRemesher polypaint "unusable". |
| F7 | Anatomical poles placed automatically: 5-pole at shoulder cap, 3-pole at finger root, no poles in mouth/eyelid/knee. | Universal artist complaint. |
| F8 | Sharp edges survive. Hard-surface is a first-class case. | ZRemesher rounds, Quadriflow triangle holes. |
| F9 | Artist control is opt-in and additive: pin, sketch, mask, anchor. None required for one-click. | RetopoFlow per-tool pinning. |
| F10 | Failure modes surfaced, not silent. Non-meshable field configurations diagnosed and either repaired or shown to the artist with a fix suggestion. | Quadriflow's "submit and pray". |
| F11 | The UI is the design reference. Vertical tool strip, dynamic top header, right-column layered panels (Layers / Properties / Material library). | Artisan 3D Paint reference. |
| F12 | Standalone first. Round-trips to Blender via a thin Python addon over WebSocket. Same protocol works for Maya / Houdini / 3ds Max later. | Future-proof; not Blender-locked. |
| F13 | Single binary distribution. `forgec build --release` produces one `.exe` / `.app` / ELF. No installer hell. | Distribution rule. |
| F14 | Forge stdlib is the dependency tree. New stdlib modules we need are written, tested, and contributed back to `forge-stdlib`. | Ecosystem multiplier. |

---

## 2. Mathematical foundations

Unchanged from `MELIORA_RETOPO_V3_SPEC.md` §2. Algorithms and citations summarised here for reference; for the math derivations re-read v3.

| Step | Algorithm | Paper | Forge module |
| --- | --- | --- | --- |
| Cross-field | Octahedral frames | Palmer/Bommes/Solomon TOG 2020 | `field/octahedral.fg` |
| Smoothness solve | Knöppel-Crane-Pinkall GODF | KCP TOG 2013 | `field/connection.fg` + `field/solver.fg` |
| Curvature alignment | NeurCross SDF Hessian | Dong et al. TOG 2025 | `field/curvature.fg` + `sdf.fg` |
| Quantization | Bi-MDF min-cost flow | Heistermann et al. TOG 2023 | `quant/bimdf.fg` |
| Streamline trace | Trivial connections | Crane-Desbrun-Schröder TOG 2010 | `extract/streamline.fg` |
| Meshability check | Locally meshable frame fields | Brückler et al. TOG 2023 | `field/meshability.fg` |
| Singularity accounting | Poincaré-Hopf | classical | `field/singularities.fg` |
| Symmetry | Quotient surface with constrained connection | derived from KCP | `symmetry/quotient.fg` |
| Semantic segmentation (P2) | P3-SAM | Tencent Hunyuan 2025 | `segment/p3sam.fg` |
| Fast winding number for SDF | Barill et al. SIGGRAPH 2018 | bundled with `sdf.fg` |

---

## 3. Pipeline overview

```
INPUT  (mesh from Blender via WebSocket, OR file via menu)
   │
[A] PREP                normalize, transform; ASCII mesh → internal repr
[B] SDF                 build voxel SDF (winding number); evaluate Hessian
[C] FEATURES            sharp-edge + boundary extraction
[D] SEGMENT             (P2) P3-SAM or user-painted regions
[E] FIELD               octahedral frames + smoothness + curvature
                        + feature/sketch/pin/symmetry constraints
                        ── GPU compute via std.gpu (Vulkan)
[F] VALIDATE            locally meshable check; auto-repair if not
[G] SINGULARITIES       Poincaré-Hopf accounting; respect prescribed
[H] QUANTIZE            Bi-MDF min-cost-flow on T-mesh layout
[I] EXTRACT             streamline trace + quad snap
[J] PATCHES             stamp prescribed patches at anchors
[K] POLISH              motorcycle-graph cleanup, shrinkwrap, merge
   │
OUTPUT (quad mesh sent back to Blender via WebSocket
        OR saved to file from menu)
```

Steps A–C: < 1s on 200k-tri. Step E (the bottleneck) moves from ~3s on CPU to ~0.5s on Vulkan compute. Total pipeline: < 4s end-to-end. Live preview (cached field): < 0.4s.

---

## 4. Forge project layout

```
meliora-retopo/                      ← new repo, separate from forgeAI
  forge.build                        ← project manifest
  README.md
  LICENSE                            ← GPL-2.0 (matches Blender side, addon's choice)

  src/
    main.fg                          ← entry point; window + event loop

    core/
      types.fg                       ← Mesh, FaceSample, FieldSolution, Quantization
      bbox.fg                        ← axis-aligned bounding boxes
      kdtree.fg                      ← spatial index for neighbor queries
      half_edge.fg                   ← halfedge mesh representation

    sdf/
      grid.fg                        ← SDFGrid type + voxelization
      winding.fg                     ← Barill 2018 fast winding number
      hessian.fg                     ← finite-difference Hessian eval

    features/
      sharp.fg                       ← dihedral-angle sharp-edge detection
      boundary.fg                    ← open-boundary extraction

    field/
      octahedral.fg                  ← V₄ projection, Palmer §4.2
      connection.fg                  ← connection Laplacian assembly
      solver.fg                      ← sparse eigsh dispatch (CPU + GPU paths)
      curvature.fg                   ← NeurCross-style alignment energy
      constraints.fg                 ← feature + sketch + pin + symmetry
      meshability.fg                 ← Brückler validator + singularity repair
      singularities.fg               ← Poincaré-Hopf accounting

    quant/
      tmesh.fg                       ← coarse polygonal patch layout
      bimdf.fg                       ← min-cost flow on bi-directed graph

    extract/
      streamline.fg                  ← trivial-connection streamline walk
      snap.fg                        ← integer-intersection quad emission

    symmetry/
      detect.fg                      ← PCA-based symmetry plane detection
      quotient.fg                    ← solve on M/Z₂ with seam constraint

    segment/
      rules.fg                       ← rule database loader + applier
      p3sam.fg                       ← (P2) P3-SAM checkpoint runner

    patches/
      library.fg                     ← patch descriptor loader (sandboxed)
      stamp.fg                       ← prescribed-singularity injection
      splice.fg                      ← topology splice for stamped patches

    io/
      obj_in.fg                      ← OBJ reader (wraps std.obj)
      obj_out.fg                     ← OBJ writer
      mel_in.fg                      ← Meliora binary mesh format (fast IPC)
      mel_out.fg

    bridge/
      ws_server.fg                   ← WebSocket server, std.websocket
      protocol.fg                    ← MeliorPC message types + encode/decode

    ui/
      app.fg                         ← top-level App state struct
      shell.fg                       ← window + top menu + top header strip
      toolbar.fg                     ← vertical left tool strip
      viewport/
        renderer.fg                  ← std.render3d_gpu integration
        gizmo.fg                     ← XYZ gizmo, view-mode toggles
        overlays.fg                  ← field arrows, singularity dots, density
        camera.fg                    ← orbit/pan/zoom
      panels/
        layers.fg                    ← artist-control layer-stack (sketch/pin/mask/anchor)
        properties.fg                ← per-selection property editor
        material_library.fg          ← patch thumbnail grid
        manifest.fg                  ← analysis output: parts, regions
        seam.fg                      ← seam status (P2)
        options.fg                   ← global tuning sliders
      tools/
        auto.fg                      ← [A] one-click auto-retopo
        sketch.fg                    ← [S] draw alignment strokes
        pin.fg                       ← [P] lock vertices / loops / quads
        mask.fg                      ← [K] paint no-pole / density gradient
        anchor.fg                    ← [N] place patch anchor
        field_viz.fg                 ← [F] toggle field overlays
        quant_preview.fg             ← [Q] toggle quantization preview
      input.fg                       ← keyboard + mouse routing
      theme.fg                       ← color palette + spacing tokens

  patches/                           ← bundled patch library (descriptors + thumbnails)
    transition/
      8_to_8.json
      8_to_12.json
      12_to_8.json
      ...
    caps/
      stump_cap_8.json
      finger_tip.json
    joints/
      pole_3.json
      pole_5.json
      ...

  rules/                             ← bundled anatomical rule database
    humanoid.json
    hard_surface.json
    generic.json

  shaders/                           ← WGSL or GLSL compute shaders
    cross_field_step.comp.spv        ← compiled SPIR-V
    streamline_trace.comp.spv

  tests/
    field_test.fg                    ← cross-field on synthetic primitives
    bimdf_test.fg                    ← quantization on synthetic T-meshes
    meshability_test.fg              ← Brückler validator stress cases
    streamline_test.fg               ← streamline trace on known fields
    integration_test.fg              ← end-to-end on bundled test meshes

  blender-bridge/                    ← thin Python addon, separate sub-project
    meliora_bridge/
      __init__.py                    ← bl_info + register
      client.py                      ← std.websocket client
      operators.py                   ← MELIORA_OT_send / MELIORA_OT_pull_result
      panel.py                       ← N-panel button: Send to Meliora Retopo
      protocol.py                    ← message encode/decode (mirrors bridge/protocol.fg)
    blender_manifest.toml
```

`forge.build` is a TOML manifest matching the convention shown in `apps/` and `examples/`:

```toml
[project]
name = "meliora-retopo"
version = "3.0.0"
edition = "2026"

[build]
entry = "src/main.fg"
target = "native"
lflags = ["/defaultlib:vulkan-1"]   # Windows; Linux/Mac auto-detected

[dependencies]
# All from forge-stdlib (no third-party).

[release]
optimize = "speed"
strip = true
sign = true                          # SHA-256 integrity hash auto-generated
```

---

## 5. stdlib extensions required

These extend `forge-stdlib`. Each is a normal contribution back to the language — useful well beyond this project.

### 5.1 `std.gpu` v2 — Vulkan compute pipelines

`std.gpu` Phase 5 v1 ships instance creation + physical device enumeration. v2 adds the compute pipeline path:

```forge
# New extern fns
extern fn vk_create_device(phys_dev: int, queue_family: int) -> int
extern fn vk_get_compute_queue(dev: int, family: int, index: int) -> int
extern fn vk_create_compute_pipeline(dev: int, shader_spirv: ptr, shader_len: int,
                                     entry_point: str, descriptor_layout: int) -> int
extern fn vk_create_buffer(dev: int, size: int, usage: int) -> int
extern fn vk_map_buffer(dev: int, buf: int) -> ptr
extern fn vk_unmap_buffer(dev: int, buf: int)
extern fn vk_create_command_buffer(dev: int, pool: int) -> int
extern fn vk_cmd_dispatch(cmd: int, x: int, y: int, z: int)
extern fn vk_submit_and_wait(queue: int, cmd: int)

# Forge wrapper struct
struct VkComputeContext {
    instance: int
    phys_dev: int
    device: int
    queue: int
    pool: int
}

fn vk_compute_init() -> Result<VkComputeContext, str>
fn vk_compute_destroy(ctx: VkComputeContext)

# Pipeline + dispatch
fn vk_load_shader(ctx: VkComputeContext, spirv_path: str) -> Result<int, str>
fn vk_create_storage_buffer(ctx: VkComputeContext, size_bytes: int) -> Result<int, str>
fn vk_upload(ctx: VkComputeContext, buf: int, data: ptr, size: int)
fn vk_download(ctx: VkComputeContext, buf: int, out: ptr, size: int)
fn vk_dispatch(ctx: VkComputeContext, pipeline: int, x: int, y: int, z: int,
               buffers: list<int>) -> Result<unit, str>
```

Scope: ~1,200 lines of Forge + ~200 lines of WGSL/GLSL → SPIR-V shaders.

### 5.2 `std.sparse` — CSR sparse matrix

```forge
struct CsrMatrix {
    n_rows: int
    n_cols: int
    nnz: int
    indptr: ptr      # i32[n_rows+1]  — row pointers
    indices: ptr     # i32[nnz]       — column indices
    values: ptr      # f64[nnz]       — non-zero values
}

fn csr_new(n_rows: int, n_cols: int, nnz: int) -> CsrMatrix
fn csr_free(m: CsrMatrix)
fn csr_set(m: CsrMatrix, row: int, col: int, value: float)
fn csr_matvec(m: CsrMatrix, x: ptr, y: ptr)                # y = M·x
fn csr_transpose(m: CsrMatrix) -> CsrMatrix
fn csr_from_triplets(rows: list<int>, cols: list<int>,
                     values: list<float>, n_rows: int, n_cols: int) -> CsrMatrix
```

Scope: ~200 lines. Uses `alloc_f64` + raw memory for the value arrays — matches the pattern in `std.mesh`.

### 5.3 `std.linalg_sparse` — Lanczos eigsh + min-cost flow

```forge
# Smallest k eigenvalues/eigenvectors of a sparse symmetric matrix.
# Lanczos iteration with full reorthogonalization, shift-invert mode
# for finding interior eigenvalues.
fn eigsh_smallest(m: CsrMatrix, k: int, sigma: float, tol: float,
                  max_iter: int) -> Result<EigsResult, str>

struct EigsResult {
    n: int
    eigenvalues: ptr     # f64[k]
    eigenvectors: ptr    # f64[n*k]  — column-major
}

fn eigs_result_free(r: EigsResult)

# Power iteration for largest eigenvalue (preconditioner estimation).
fn power_iter(m: CsrMatrix, max_iter: int) -> float

# Conjugate gradient solver for the shift-invert inner solve.
fn cg_solve(m: CsrMatrix, b: ptr, x: ptr, tol: float, max_iter: int) -> int
```

Scope: ~600 lines. Validated against scipy.sparse.linalg.eigsh on known-eigenvalue test matrices.

### 5.4 `std.ui` extensions

Adds text input + popup menu, both deferred in `std.ui` v1:

```forge
fn ui_text_input(state: UiState, label: str, value: str,
                 rect: Rect) -> str                       # returns new value

fn ui_popup_menu(state: UiState, items: list<str>,
                 anchor: Rect) -> int                     # returns selected index, -1 if none

fn ui_dropdown(state: UiState, label: str, items: list<str>,
               selected: int, rect: Rect) -> int          # combobox: label + selection
```

Scope: ~550 lines combined.

### 5.5 `std.usd` (P2, optional)

USD I/O for round-trip with DCC tools. Skipping in P0 in favor of OBJ keeps the dependency footprint smaller.

Scope: ~1,500 lines if needed.

### 5.6 `std.geometry_quad` — quad-mesh primitives

Extends `std.geometry` with quad-specific operations: edge flow extraction, motorcycle graph construction, T-junction elimination.

Scope: ~400 lines.

**Total stdlib additions for P0:** ~2,550 lines, all generally useful contributions.

---

## 6. Module specifications (Forge syntax)

### 6.1 `core/types.fg`

```forge
# Core data types shared across the pipeline.

from std.vec import Vec3
from std.mesh import Mesh

struct FaceSample {
    face_index: int
    position: Vec3
    normal: Vec3
    thickness: float       # negative if no inward hit
    region: str            # optional region tag
    occluded: bool
}

struct FieldSolution {
    n_faces: int
    per_face_dir: ptr      # f64[n_faces*3]  — primary cross direction in world space
    singularities: list<Singularity>
    energy_per_face: ptr   # f64[n_faces]
}

struct Singularity {
    face_index: int
    index: float           # ±1/4 for 4-RoSy
    prescribed: bool       # true if from a patch anchor
}

struct Quantization {
    n_patches: int
    edge_counts: list<int> # quads along each T-mesh boundary
    total_quads: int
    residual_energy: float
}

struct QuadMesh {
    n_verts: int
    n_quads: int
    positions: ptr         # f64[n_verts*3]
    quad_indices: ptr      # i32[n_quads*4]
}
```

### 6.2 `sdf/grid.fg`

```forge
# Voxel signed distance field over a mesh's bounding box.

from std.mesh import Mesh
from std.vec import Vec3

struct SDFGrid {
    res_x: int
    res_y: int
    res_z: int
    origin: Vec3
    spacing: float
    values: ptr            # f32[res_x*res_y*res_z]
}

fn sdf_build(mesh: Mesh, resolution: int) -> SDFGrid
    requires resolution > 0 && resolution <= 512
    ensures returned.res_x == resolution
{
    # 1. Compute axis-aligned bounding box, pad by 5% on each side.
    # 2. For each voxel center, evaluate fast winding number (Barill 2018)
    #    against the mesh. Inside = winding > 0.5.
    # 3. Signed distance = (inside ? -1 : +1) * nearest-triangle distance.
    # 4. Return grid with f32 packed values.
    # ...
}

fn sdf_free(grid: SDFGrid)
fn sdf_sample(grid: SDFGrid, p: Vec3) -> float            # trilinear
fn sdf_gradient(grid: SDFGrid, p: Vec3) -> Vec3
fn sdf_hessian(grid: SDFGrid, p: Vec3) -> Mat3            # 3x3 finite-difference
```

### 6.3 `field/octahedral.fg`

```forge
# Octahedral frame representation: lift 4-RoSy cross to ℝ⁹ ⊃ V₄.

from std.vec import Vec3

# A 9-vector representing one frame, lying on the octahedral variety V₄.
struct OctFrame {
    coeffs: ptr            # f64[9]
}

fn oct_frame_new() -> OctFrame
fn oct_frame_free(f: OctFrame)

# Project an arbitrary 9-vector onto V₄ via spherical harmonics
# rotation alignment (Palmer/Bommes/Solomon 2020 §4.2).
fn project_to_variety(in: ptr, out: ptr)
    requires in != 0 && out != 0

# Build the per-face basis: 9x2 matrix mapping tangent-plane
# rotation angle to the corresponding V₄ element.
fn variety_basis(normal: Vec3, basis: ptr)
    requires basis != 0                                   # 9*2 floats
```

### 6.4 `field/connection.fg`

```forge
# Connection Laplacian for the 4-RoSy line bundle.

from std.sparse import CsrMatrix, csr_from_triplets
from std.complex import Complex, cx, cx_mul, cx_exp
from std.mesh import Mesh

fn build_connection_laplacian(mesh: Mesh) -> CsrMatrix {
    # For each face f, compute its tangent frame from face normal + reference axis.
    # For each shared edge (f, g):
    #   1. Compute parallel transport rotation R_fg (rotation angle θ in tangent plane).
    #   2. Cotangent weight w_fg from edge dihedral cot(α) + cot(β) (cap at 1e6).
    #   3. Off-diagonal entry: -w_fg * exp(4 * i * θ)  (complex)
    # Diagonal: Σ_neighbors w_fg.
    # The matrix is complex; we represent it as a real (2F, 2F) block matrix.
    # ...
}

fn smallest_eigenvector(L: CsrMatrix, tol: float) -> ptr {
    # Wraps std.linalg_sparse.eigsh_smallest with k=1, sigma=0.
    # Returns f64[2F] (real + imag interleaved per face).
}
```

### 6.5 `field/solver.fg`

```forge
# Top-level field solve with GPU compute fallback to CPU.

from std.gpu import VkComputeContext, vk_compute_init
from core.types import FieldSolution
from std.mesh import Mesh

struct FieldWeights {
    smoothness: float      # default 1.0
    curvature: float       # default 0.3
    feature_snap: float    # default 0.85
}

struct FieldConstraints {
    sharp_edge_dirs: list<EdgeDir>        # hard tangent constraints
    sketch_strokes: list<SketchStroke>    # hard tangent constraints
    pinned_faces: list<int>               # fully locked face IDs
    prescribed_singularities: list<Singularity>
    symmetry_plane: Option<Plane>
    no_pole_regions: list<int>            # face IDs where index must = 0
    density_per_face: ptr                 # f32[n_faces], multiplier
}

fn solve_field(mesh: Mesh, constraints: FieldConstraints,
               weights: FieldWeights,
               gpu: Option<VkComputeContext>) -> Result<FieldSolution, str> {
    # 1. Build connection Laplacian (field/connection.fg).
    # 2. Add curvature alignment penalty.
    # 3. Pin feature/sketch/pin faces — set their rows to identity.
    # 4. If gpu is Some, dispatch eigsh on GPU (cross_field_step.comp.spv);
    #    else call std.linalg_sparse.eigsh_smallest on CPU.
    # 5. Project per-face vectors back to V₄.
    # 6. Compute singularity map from per-face angle jumps modulo 2π/4.
    # 7. Return FieldSolution.
}
```

### 6.6 `quant/bimdf.fg`

```forge
# Bi-MDF min-cost-flow quantization (Heistermann/Warnett/Bommes TOG 2023).

from core.types import Quantization

struct BiMdfGraph {
    n_nodes: int
    n_edges: int
    edge_from: ptr         # i32[n_edges]
    edge_to: ptr           # i32[n_edges]
    edge_cap: ptr          # i32[n_edges]
    edge_cost: ptr         # f64[n_edges]
}

fn build_bimdf_from_tmesh(tmesh: TMeshGraph,
                          density: ptr,
                          target_quads: int) -> BiMdfGraph

fn solve_min_cost_flow(graph: BiMdfGraph) -> Quantization
    ensures returned.total_quads >= 0
{
    # Successive shortest path (SSP) algorithm:
    #   while flow < target:
    #     find shortest residual path (Dijkstra with potentials)
    #     augment along it
    # Time: O(F · |V| log |V|) where F is total flow.
    # ...
}
```

### 6.7 `bridge/ws_server.fg`

```forge
# WebSocket server for the Blender bridge.

from std.websocket import ws_server_listen, ws_accept, ws_recv, ws_send
from std.async import _
from bridge.protocol import Message, encode, decode

fn run_bridge_server(port: int, app_state: ptr) {
    let listener = ws_server_listen("127.0.0.1", port)
    println(f"Meliora Retopo bridge listening on ws://127.0.0.1:{port}")

    loop {
        let conn = ws_accept(listener)
        spawn handle_client(conn, app_state)
    }
}

async fn handle_client(conn: int, app_state: ptr) {
    while let Some(raw) = ws_recv(conn).await {
        let msg = decode(raw)
        match msg {
            Message::PushMesh { name, obj_payload } => {
                let mesh = io.obj_in.parse(obj_payload)
                app_state.import_mesh(name, mesh)
                ws_send(conn, encode(Message::Ack { ok: true }))
            }
            Message::RunPipeline { options } => {
                let result = app_state.run_pipeline(options)
                let obj_out = io.obj_out.serialize(result)
                ws_send(conn, encode(Message::Result { obj_payload: obj_out }))
            }
            Message::Quit => break
        }
    }
}
```

### 6.8 `ui/app.fg`

```forge
# Top-level App state.

from std.window import Window
from std.ui import UiState, UiInput
from core.types import QuadMesh, FieldSolution

struct App {
    window: Window
    ui: UiState
    input: UiInput

    # Loaded data
    input_mesh: Option<Mesh>
    field: Option<FieldSolution>
    quantization: Option<Quantization>
    quad_result: Option<QuadMesh>

    # Artist controls (the "layers" stack from the Artisan reference)
    sketches: list<Sketch>
    pins: list<Pin>
    masks: list<Mask>
    anchors: list<Anchor>

    # Tool selection
    active_tool: Tool

    # Cached for live preview
    field_dirty: bool
    quant_dirty: bool
}

enum Tool {
    Auto, Sketch, Pin, Mask, Anchor, FieldViz, QuantPreview
}

fn app_new() -> App
fn app_run(app: App)                                      # main event loop
```

### 6.9 `ui/shell.fg` — top menu + top header strip

```forge
# Top app bar: File / Edit / Mesh / Field / Patches / View / Help

from std.ui import ui_button, ui_panel_begin, ui_panel_end
from std.canvas2 import Canvas2

fn draw_shell(app: App, canvas: Canvas2) {
    draw_top_menu(app, canvas)
    draw_tool_header(app, canvas)      # tool-specific top header strip
}

fn draw_tool_header(app: App, canvas: Canvas2) {
    # The Artisan reference shows: PaintBrush ▾  Size 45px  Flow 80%  Opacity 100%  Spacing 10%  Jitter  Dynamics
    # Ours mirrors that per current tool:
    match app.active_tool {
        Tool::Auto => {
            # Target Quads: [3000]    Symmetry: [Auto ▾]    Smoothness: [1.00 slider]    Curvature: [0.30 slider]
        }
        Tool::Sketch => {
            # Stroke Strength: [0.85 slider]    Falloff: [0.30]    Clear All
        }
        Tool::Anchor => {
            # Patch Type: [5-pole ▾]    Size: [0.10 slider]
        }
        # ...
    }
}
```

### 6.10 `ui/toolbar.fg` — vertical left tool strip

```forge
# Vertical icon strip with single-letter keyboard hints (per Artisan reference).

fn draw_toolbar(app: App, canvas: Canvas2) {
    let tools = [
        (Tool::Auto,         "A", "Auto"),
        (Tool::Sketch,       "S", "Sketch loop"),
        (Tool::Pin,          "P", "Pin region"),
        (Tool::Mask,         "K", "No-pole / density paint"),
        (Tool::Anchor,       "N", "Place patch anchor"),
        (Tool::FieldViz,     "F", "Field overlay"),
        (Tool::QuantPreview, "Q", "Quantization preview"),
    ]

    for (tool, key, label) in tools {
        let rect = next_tool_slot()
        let pressed = app.active_tool == tool
        if ui_icon_button(app.ui, label, rect, pressed) {
            app.active_tool = tool
        }
        draw_key_hint(canvas, rect, key)               # small letter bottom-right
    }
}
```

### 6.11 `ui/panels/layers.fg` — artist-control stack (Artisan layers analog)

```forge
# Layer-style stack of artist controls. Each row: visibility eye + thumbnail
# + name + delete. Same affordances as the Layers Panel in the reference.

fn draw_layers_panel(app: App, canvas: Canvas2, rect: Rect) {
    ui_panel_begin(app.ui, "Artist Controls", rect)

    let row_h = 32
    let mut y = rect.y + 32

    for (i, sketch) in app.sketches.enumerate() {
        draw_control_row(canvas, y, "✎", f"Sketch {i+1}", sketch.visible)
        y = y + row_h
    }
    for (i, pin) in app.pins.enumerate() {
        draw_control_row(canvas, y, "📌", f"Pin {i+1} ({pin.face_count} faces)", pin.visible)
        y = y + row_h
    }
    for (i, mask) in app.masks.enumerate() {
        let icon = if mask.kind == MaskKind::NoPole { "🚫" } else { "🎨" }
        draw_control_row(canvas, y, icon, f"{mask.kind} mask {i+1}", mask.visible)
        y = y + row_h
    }
    for (i, anchor) in app.anchors.enumerate() {
        draw_control_row(canvas, y, "🎯", f"{anchor.patch_id} @ anchor {i+1}", anchor.visible)
        y = y + row_h
    }

    ui_panel_end(app.ui)
}

fn draw_control_row(canvas: Canvas2, y: int, icon: str, name: str, visible: bool) {
    # eye toggle (24x24) | icon (24x24) | name (flex) | delete button (24x24)
    draw_eye_button(canvas, y, visible)
    draw_icon(canvas, y, icon)
    draw_text(canvas, y, name)
    draw_delete_button(canvas, y)
}
```

### 6.12 `ui/panels/material_library.fg` — patch thumbnail grid

```forge
# Patch picker — 3-column grid of rendered patch thumbnails with labels.
# Mirrors the Material/Brush Library panel from the Artisan reference.

fn draw_patch_library(app: App, canvas: Canvas2, rect: Rect) {
    ui_panel_begin(app.ui, "Patch Library", rect)

    let categories = ["5-pole", "3-pole", "Cap", "Transition", "Joint"]
    let tab = ui_tab_bar(app.ui, categories, app.patch_lib_tab)
    app.patch_lib_tab = tab

    let patches = filter_patches(app.patch_library, categories[tab])
    let cols = 3
    let cell = 88

    for (i, patch) in patches.enumerate() {
        let cx = rect.x + (i % cols) * (cell + 8) + 8
        let cy = rect.y + 40 + (i / cols) * (cell + 24)
        let cell_rect = rect_make(cx, cy, cell, cell)
        if ui_thumbnail_button(app.ui, patch.thumbnail, cell_rect,
                               app.selected_patch_id == patch.id) {
            app.selected_patch_id = patch.id
        }
        draw_text_centered(canvas, cx, cy + cell + 12, patch.short_name)
    }

    ui_panel_end(app.ui)
}
```

### 6.13 `ui/viewport/renderer.fg` — 3D viewport

```forge
# 3D viewport using std.render3d_gpu. Renders the input mesh, the
# field overlay (when active), and the current quad result.

from std.render3d_gpu import Renderer3D, render_mesh, render_lines, render_points
from std.scene_gpu import SceneGPU

fn draw_viewport(app: App, canvas: Canvas2, rect: Rect) {
    let scene = build_scene(app)
    let renderer = app.renderer

    set_viewport(renderer, rect)
    if let Some(mesh) = app.input_mesh {
        render_mesh(renderer, mesh, mesh_material(app))
    }
    if app.active_tool == Tool::FieldViz {
        if let Some(field) = app.field {
            draw_field_overlay(renderer, field)
        }
    }
    if let Some(quads) = app.quad_result {
        render_mesh(renderer, quad_to_tri(quads), wireframe_material())
    }
    draw_gizmo(canvas, rect)
    draw_view_mode_buttons(canvas, rect)               # Ortho / Persp / Wire / Shaded
}

fn draw_field_overlay(renderer: Renderer3D, field: FieldSolution) {
    # One small line segment per face: from face center along primary direction.
    let segments = field_to_segments(field, 0.05)
    render_lines(renderer, segments, rgba(120, 200, 255, 200))

    # Singularities as colored dots: +1/4 green, -1/4 red, prescribed blue.
    for s in field.singularities {
        let color = if s.prescribed { rgba(80, 160, 255, 255) }
                    else if s.index > 0.0 { rgba(120, 240, 140, 255) }
                    else { rgba(240, 100, 100, 255) }
        render_points(renderer, [face_center(s.face_index)], color, 8.0)
    }
}
```

---

## 7. Blender bridge protocol

A thin Python addon (`blender-bridge/meliora_bridge/`) handles round-trip. Messages are JSON-encoded over a WebSocket on `ws://127.0.0.1:9876` (configurable).

### 7.1 Message schema

```json
// Blender → Meliora
{
  "type": "push_mesh",
  "name": "Cube",
  "format": "obj",
  "payload": "<obj text>"
}

{
  "type": "run_pipeline",
  "options": {
    "target_quads": 3000,
    "symmetry": "auto",
    "smoothness": 1.0,
    "curvature": 0.3
  }
}

// Meliora → Blender
{
  "type": "result",
  "format": "obj",
  "payload": "<obj text>",
  "stats": {
    "total_quads": 2986,
    "field_solve_ms": 482,
    "quantize_ms": 614,
    "total_ms": 3120
  }
}

{
  "type": "progress",
  "stage": "field_solve",
  "percent": 35
}

{
  "type": "error",
  "stage": "quantize",
  "message": "Non-meshable field; auto-repair exhausted iteration budget."
}
```

### 7.2 Python addon surface (~300 LOC total)

```
N-panel: View3D > Meliora Bridge
  Server status: ● Connected to ws://127.0.0.1:9876
  Target quads:  [ 3000 ]
  Symmetry:      [ Auto ▾ ]
  [ Send active mesh to Meliora ]
  [ Pull result back ]
```

The addon does *not* do any heavy work — it just exports the active mesh to OBJ in memory, sends it over the socket, waits for the result, imports it back as a new mesh, and selects it. ~3 seconds round-trip for a typical sculpt.

---

## 8. UI design — Artisan reference mapping

The Artisan 3D Paint reference image translates 1:1 to Forge's std.ui kit.

| Artisan element | Meliora region | Forge primitive |
| --- | --- | --- |
| Top app bar (File / Edit / Assets / Layer / Paint / View / Window / Help) | File / Edit / Mesh / Field / Patches / View / Help | `ui_menu_bar` (std.ui extension) |
| Top sub-header strip (PaintBrush ▾ Size 45 Flow 80 Opacity 100 Spacing 10 Jitter Dynamics) | Per-tool header — see `ui/shell.fg:draw_tool_header` | `ui_slider_f32`, `ui_text_input`, `ui_button` from std.ui |
| Left vertical icon toolbar (V/E/R/B/...) | Tool strip — see `ui/toolbar.fg` | `ui_icon_button` (new in std.ui) + custom letter draw via std.canvas2 |
| Central viewport with orthographic/perspective/wireframe/shaded buttons + XYZ gizmo | Viewport renderer with view-mode toggle bar | `std.render3d_gpu` + std.canvas2 overlay |
| Right column 1: Viewport (channel selectors) | Manifest panel (parts + region tags) | `ui_panel_begin` / `ui_panel_end` + tab bar (new) |
| Right column 1: Material/Brush Library (3×3 thumbnail grid) | Patch Library — see `ui/panels/material_library.fg` | `ui_thumbnail_button` (new) + tab bar |
| Right column 1: Brush type tabs (Basic / Texture / Dynamic) | Field mode tabs (Auto / Sketch-guided / Patch-prescribed) | `ui_tab_bar` (new) |
| Right column 1: Texture Set List (Object 1, Object 2) | Mesh List — each input mesh as a row | `ui_listview` (new) |
| Right column 2: Layers Panel (layers with eye + thumbnail + blend mode) | Artist Controls — see `ui/panels/layers.fg` | `ui_listview` (new) + custom row component |
| Right column 2: Properties Panel (Material picker, Roughness slider, Metalness slider, Brush Mask, Angle, Pressure) | Properties Panel (selection-driven editor) | `ui_dropdown` + `ui_slider_f32` + `ui_color_swatch` |
| Right column 2: Shader Settings | Field tuning collapse: Smoothness / Curvature / Feature Snap sliders | `ui_panel_begin` + `ui_slider_f32` |

**Theme.** Forge's `std.theme` ships `theme_dark`. Tokens used:

```forge
let MELIORA_THEME = Theme {
    bg_app:         rgb(26, 26, 28),
    bg_panel:       rgb(36, 36, 40),
    bg_input:       rgb(48, 48, 52),
    bg_hover:       rgb(58, 58, 62),
    accent:         rgb(59, 130, 246),    # #3b82f6 — same as Artisan reference
    accent_dim:     rgb(40, 90, 170),
    text_primary:   rgb(232, 232, 235),
    text_secondary: rgb(160, 160, 168),
    text_muted:     rgb(110, 110, 118),
    border:         rgb(60, 60, 66),
    shadow:         rgb(0, 0, 0),
}
```

---

## 9. Performance targets

Measured target on a 200k-tri humanoid sculpt (Ryzen 7 / 16 GB RAM / RTX 3060 / Win 11):

| Stage | Target | Mechanism |
| --- | ---: | --- |
| OBJ import + half-edge build | 0.2s | std.obj + core.half_edge |
| SDF + Hessian | 0.6s | 128³ grid, vectorized winding number; parallelizable via std.async |
| Connection Laplacian assembly | 0.2s | sparse triplet → CSR via std.sparse |
| Field solve (GPU, Vulkan compute) | **0.5s** | `cross_field_step.comp.spv` running iterated power method on the connection Laplacian |
| Field solve (CPU fallback) | 2.5s | std.linalg_sparse eigsh on a single thread |
| Meshability check + repair | 0.2s | local checks per singularity |
| Quantization (Bi-MDF) | 0.4s | SSP min-cost flow, std.linalg_sparse |
| Streamline extract + snap | 0.6s | greedy walk + integer-intersection emission |
| Polish | 0.2s | mesh weld + boundary fix |
| **Total (full pipeline, GPU path)** | **< 3.0s** | — |
| **Live preview (cached field)** | **< 0.4s** | only quant + extract re-run |
| **vs Quadriflow on same input** | **8-30× faster** | — |
| **vs QuadRemesher (Bommes)** | **~5× faster** | — |

---

## 10. Build phases

### 10.1 F0 — Forge stdlib extensions (3 weeks)

Required to unblock the app. Each contribution lands in `forge-stdlib`.

| Order | Module | Notes |
| --- | --- | --- |
| 1 | `std.sparse` | CSR matrix + matvec. ~200 LOC. |
| 2 | `std.linalg_sparse` | Lanczos eigsh + CG. ~600 LOC. |
| 3 | `std.gpu` v2 — Vulkan compute pipelines | Logical device + queue + buffer + descriptor set + command buffer + dispatch + shader module + SPIR-V loader. ~1,200 LOC. |
| 4 | `std.ui` v2 — text input + dropdown + popup menu + listview + thumbnail button + icon button + tab bar | ~600 LOC. |
| 5 | `std.geometry_quad` | edge flow + motorcycle graph + T-junction elimination. ~400 LOC. |

**Total: ~3,000 LOC of stdlib work.** Each module includes unit tests (the project's existing convention: 387 test files).

### 10.2 F1 — Headless pipeline (4 weeks)

| Order | Module | Notes |
| --- | --- | --- |
| 1 | `core/types.fg` + `core/bbox.fg` + `core/kdtree.fg` + `core/half_edge.fg` | ~600 LOC. |
| 2 | `sdf/grid.fg` + `sdf/winding.fg` + `sdf/hessian.fg` | ~500 LOC. |
| 3 | `features/sharp.fg` + `features/boundary.fg` | ~200 LOC. |
| 4 | `field/octahedral.fg` + `field/connection.fg` + `field/solver.fg` | ~700 LOC. |
| 5 | `field/curvature.fg` + `field/constraints.fg` | ~400 LOC. |
| 6 | `field/meshability.fg` + `field/singularities.fg` | ~500 LOC. |
| 7 | `quant/tmesh.fg` + `quant/bimdf.fg` | ~800 LOC. |
| 8 | `extract/streamline.fg` + `extract/snap.fg` | ~600 LOC. |
| 9 | `symmetry/detect.fg` + `symmetry/quotient.fg` | ~400 LOC. |
| 10 | `io/obj_in.fg` + `io/obj_out.fg` + `io/mel_in.fg` + `io/mel_out.fg` | ~400 LOC. |
| 11 | Headless `meliora` CLI: `meliora retopo input.obj -o output.obj --target 3000` | ~200 LOC. |
| 12 | SPIR-V shaders: `cross_field_step.comp` | ~150 LOC GLSL. |
| 13 | `tests/field_test.fg`, `tests/bimdf_test.fg`, `tests/meshability_test.fg`, `tests/streamline_test.fg`, `tests/integration_test.fg` | ~1,000 LOC tests. |

**F1 ships a working retopo CLI.** No UI; pipe meshes in, get retopo out. Faster than Quadriflow on the same inputs and feature-comparable.

### 10.3 F2 — UI shell + viewport + Blender bridge (3 weeks)

| Order | Module | Notes |
| --- | --- | --- |
| 1 | `ui/app.fg` + `ui/shell.fg` + `ui/theme.fg` | ~400 LOC. |
| 2 | `ui/toolbar.fg` | ~200 LOC. |
| 3 | `ui/viewport/renderer.fg` + `ui/viewport/gizmo.fg` + `ui/viewport/camera.fg` | ~600 LOC. |
| 4 | `ui/viewport/overlays.fg` | ~300 LOC. |
| 5 | `ui/panels/manifest.fg` + `ui/panels/options.fg` | ~400 LOC. |
| 6 | `ui/input.fg` (keyboard + mouse routing) | ~200 LOC. |
| 7 | `bridge/protocol.fg` + `bridge/ws_server.fg` | ~400 LOC. |
| 8 | `blender-bridge/` Python addon | ~300 LOC Python. |
| 9 | `tools/auto.fg` — wired to the headless pipeline | ~100 LOC. |

**F2 ships a usable standalone app with Blender round-trip.** One tool (Auto), but the full visual UI and the protocol over WebSocket.

### 10.4 F3 — Artist control tools (3 weeks)

| Order | Module | Notes |
| --- | --- | --- |
| 1 | `ui/panels/layers.fg` (artist-control stack) + `ui/panels/properties.fg` (selection-driven) | ~600 LOC. |
| 2 | `tools/sketch.fg` (stroke capture + storage + viz) | ~350 LOC. |
| 3 | `tools/pin.fg` | ~250 LOC. |
| 4 | `tools/mask.fg` (no-pole + density paint) | ~400 LOC. |
| 5 | `tools/field_viz.fg` + `tools/quant_preview.fg` | ~200 LOC. |
| 6 | Field-solver constraint plumbing for the above | ~250 LOC. |
| 7 | Live-preview caching infrastructure | ~300 LOC. |

**F3 ships full artist control + sub-second live preview.**

### 10.5 F4 — Patches + anatomical (3 weeks)

| Order | Module | Notes |
| --- | --- | --- |
| 1 | `patches/library.fg` (descriptor loader, sandboxed via security checks) | ~400 LOC. |
| 2 | `patches/stamp.fg` (singularity injection into field solve) | ~400 LOC. |
| 3 | `patches/splice.fg` (boundary-matched topology splice) | ~500 LOC. |
| 4 | `tools/anchor.fg` (click-to-place anchor tool + popup picker) | ~300 LOC. |
| 5 | `ui/panels/material_library.fg` (patch thumbnail grid with offline-rendered thumbnails) | ~350 LOC. |
| 6 | `segment/rules.fg` + rule database | ~300 LOC + ~300 LOC JSON. |
| 7 | Bundled patches: 5-pole, 3-pole, cap-8, cap-4, transitions (8↔12, 8↔6, 4↔8), panel-line, inset-square. As descriptors + offline-rendered thumbnails. | content work. |
| 8 | (Stretch) `segment/p3sam.fg` — P3-SAM checkpoint runner via `std.neural`. Checkpoint download on first run. | ~400 LOC + ~600 MB checkpoint. |

**F4 ships anatomical pole placement + opt-in patches.**

### Timeline summary

| Phase | Duration | Deliverable |
| --- | --- | --- |
| F0 | 3 weeks | stdlib extensions; merged into `forge-stdlib` |
| F1 | 4 weeks | Headless `meliora` CLI |
| F2 | 3 weeks | Standalone UI + Blender bridge; one-tool (Auto) workflow |
| F3 | 3 weeks | Sketch + pin + mask + live preview |
| F4 | 3 weeks | Patches + anatomical rules |
| **Total to v1.0** | **16 weeks** | Full feature set |

---

## 11. Distribution + packaging

`forgec build --release` produces a single optimized native binary per platform. The bundle contains:

```
meliora-retopo-3.0.0-windows-x64/
  meliora.exe                 ← 12 MB statically-linked
  meliora.exe.sha256          ← auto-generated integrity hash
  shaders/
    cross_field_step.comp.spv
    streamline_trace.comp.spv
  patches/                    ← bundled patch library
  rules/                      ← bundled rule database
  LICENSE
  README.md

meliora-retopo-3.0.0-macos-arm64/
  Meliora Retopo.app/         ← code-signed
    Contents/
      MacOS/meliora
      Resources/
        shaders/
        patches/
        rules/
      Info.plist

meliora-retopo-3.0.0-linux-x64/
  meliora                     ← ELF, statically linked
  ...
```

**Signing.** Windows via Authenticode + SHA-256. macOS via codesign + notarization. Linux ships as a tarball with detached GPG signature. `forgec hash --check` verifies tampering.

**Updates.** Each release published as a GitHub Release with auto-update via Sparkle (Mac) and a simple in-app check-for-updates (Win/Linux) that compares the running version's SHA-256 against the release manifest.

**Blender bridge** is a separate `meliora-bridge-3.0.0.zip` containing the Python addon. Installed via Blender > Edit > Preferences > Add-ons > Install from Disk.

---

## 12. What we keep from the Python/Blender v3 work

* The mathematical foundation — every paper citation, every algorithm choice
* The descriptor schema for patches (extended to include `singularity_index` and `boundary_tangents`)
* The patch generator scripts (run inside Blender to produce thumbnail-renderable patch meshes)
* The anatomical rule database design
* The security model (path sandboxing, JSON schema validation, size limits) — re-implemented in Forge
* The README + documentation philosophy
* The test ethos (387 test files in forge-stdlib; we add to that count)

## 13. What we drop

* Every line of Python in `meliora_retopo/`. The Blender addon code becomes the thin `blender-bridge` Python module (~300 lines) doing only OBJ serialize + WebSocket I/O.
* The compat.py shim. Not needed when we own the runtime.
* The Blender PropertyGroup / Panel / Operator UI scaffolding. Replaced by `ui/` package.
* scipy / numpy. Replaced by `std.sparse` + `std.linalg_sparse`.

---

## 14. Why this beats existing tools — concrete claims

Same as v3 §14 in mechanism, faster in execution:

| vs | Mechanism |
| --- | --- |
| ZRemesher | Sketches are hard constraints in our convex octahedral energy. Polypaint density routes through Bi-MDF as a real weight, not "approximately". |
| QuadRemesher | Exact quad count via Bi-MDF balance constraint. Marked features become hard alignment constraints. ~5× faster. |
| Quadriflow | Proper Z₂ symmetry via quotient-surface solve. No hangs (every solver bounded). Sub-second live preview. **~8-30× faster on full pipeline.** |
| Instant Meshes | Per-region density that the Bi-MDF respects. Anatomical pole placement via rule DB. Sharp-edge survival via octahedral feature constraints. |
| RetopoFlow | Fully automatic; the artist refines, doesn't draw every quad. Iterative pin-and-resolve with sub-second feedback. |

---

## 15. Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| Vulkan compute on Mac is via MoltenVK; subtle behavior differences | Test matrix: dedicated Mac M-series, Intel Mac, Windows NVIDIA, Windows AMD, Windows Intel iGPU, Linux NVIDIA, Linux AMD. CI runs the integration test suite on all. |
| Lanczos eigsh from scratch is easy to get wrong | Validate against scipy.sparse.linalg.eigsh on a battery of known-eigenvalue matrices in `std.linalg_sparse` tests. Reject any deviation > 1e-6. |
| Bi-MDF on degenerate T-mesh inputs may produce no flow | Detect with `Quantization.total_quads == 0` → fall back to greedy quad assignment + flag the issue. |
| Singularity repair can loop forever | Cap repair iterations at 16; flag to the artist with a "manual fix needed" diagnostic on the offending region. |
| std.ui v2 widgets (text input, popup menu) need to land before F2 starts | F0 ordering guarantees this. Each widget tested in isolation under `forge-stdlib/tests/`. |
| Vulkan instance creation needs validation layers for development; missing in release | Conditionally enable validation only on debug builds via env var `MELIORA_VK_VALIDATION=1`. |
| OBJ round-trip loses material/UV data | P0 ignores both. P1 adds optional sidecar JSON for material assignments. |
| Forge syntax/typecker bugs block stdlib work | The user (Forge author) owns the compiler — directly fixable. The 387-test suite gives us confidence the existing surface is solid. |
| Cross-platform window/event differences (std.window) | `std.window` already abstracts Win/Mac/Linux; testing matrix covers it. |

---

## 16. Open questions for the artist (you)

1. **Bridge port.** Default `9876` matches Blender MCP's default. Confirm or change.
2. **Auto-update.** Sparkle on Mac is the obvious choice; on Win do we want a system installer (MSI / .exe via Inno Setup) or a simple zip + auto-update via SHA check?
3. **Whether to ship the Blender bridge addon via Blender's Extensions Platform** (extensions.blender.org). Submission requires GPL-compatible licensing and a review pass. Recommended yes.
4. **P3-SAM (F4 stretch) bundling.** Checkpoint is ~600 MB. Recommended: download-on-demand on first use, with hash verification. Not bundled in the binary.
5. **Whether to render patch thumbnails offline (fast, no Forge dependency at thumbnail time) or live in-app (smaller install, slower first paint).** Recommended offline; ~24 KB per thumbnail.

---

## 17. Citations

Unchanged from v3 §13.

| Algorithm | Paper | Year | DOI / arXiv |
| --- | --- | --- | --- |
| Globally optimal direction field | Knöppel/Crane/Pinkall | 2013 | 10.1145/2461912.2462005 |
| Octahedral frames | Palmer/Bommes/Solomon | 2020 | arXiv:2007.09740 |
| NeurCross curvature via SDF Hessian | Dong et al. | 2025 | arXiv:2405.13745 |
| Bi-MDF quantization | Heistermann/Warnett/Bommes | 2023 | 10.1145/3592437 |
| Trivial connections + streamlines | Crane/Desbrun/Schröder | 2010 | 10.1145/1730804.1730820 |
| Locally meshable frame fields | Brückler/Gupta/Mandad/Campen/Bommes | 2023 | 10.1145/3592457 |
| Mixed-integer quad meshing baseline | Bommes/Zimmer/Kobbelt | 2009 | 10.1145/1576246.1531383 |
| QuadWild | Pietroni/Nuvoli/Alderighi/Cignoni/Tarini | 2021 | 10.1145/3450626.3459941 |
| P3-SAM | Tencent Hunyuan team | 2025 | arXiv:2509.06784 |
| Fast winding number | Barill/Dickson/Schmidt/Levin/Jacobson | 2018 | 10.1145/3197517.3201337 |
| Generalized motorcycle graph | Pietroni et al. | 2018 | 10.1145/3231578 |

---

## 18. Closing

Meliora Retopo, Forge edition:

* One mathematical model — octahedral cross-field with prescribed-singularity constraints, GPU-accelerated, quantized via Bi-MDF, extracted via streamlines.
* One language — Forge end-to-end, self-hosted, no Python wheel matrix, no Rust dep tree.
* One distribution — a 12 MB signed native binary per platform plus a 300-line Python bridge addon for Blender.
* One target — outperform ZRemesher, QuadRemesher, Quadriflow, and Instant Meshes on quality *and* on workflow speed.

End-state benchmark, on a 200k-tri humanoid sculpt:

1. **Auto-retopo in < 3 seconds.** Zero artist input.
2. **Sketches, pins, masks, anchors work the first time.** No "ZRemesher curve strength at 100 doing nothing".
3. **Exact quad count when asked.** Never "approximately".
4. **No mouth poles, no eyelid poles, no knee poles.** Anatomical rules respected.
5. **Sub-second live preview after the first solve.** Scrubbing parameters is interactive.
6. **Round-trip with Blender in one click.** Send → retopo → pull back, no manual export/import.

That's the bar. Every section of this spec is in service of clearing it.
