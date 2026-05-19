# Meliora Retopo — Live Session Architecture

**Status:** Active design (supersedes the batch-pipeline assumption in `MELIORA_RETOPO_FORGE_SPEC.md` §3)
**Audience:** anyone implementing or modifying the core retopo engine
**Last reviewed:** 2026-05-17

---

## 0. Why this exists

ZRemesher, QuadRemesher, Quadriflow, Instant Meshes, and QuadWild all follow the same workflow shape:

```
input mesh  →  (button)  →  output mesh
                ↑
        if not happy, tweak knobs, press again
```

Every press is a fresh pipeline run that throws away the previous state. None of these tools let an artist:

* drag a target-quad-count slider and watch the mesh update,
* lock part of the result and re-solve the rest,
* insert / slide / dissolve a loop with one click,
* sketch a flow guide and see topology follow it in seconds,
* keep an edit history they can undo and redo.

This is not because those operations are inherently slow — it's because **the tools have no living data model an editor can hook into**. The mesh that comes out the bottom is a static artifact severed from the field that produced it.

Meliora Retopo's central architectural commitment is to **build that living data model from the first commit**, organized as four cached layers that compose. This document is the contract every later module honors.

---

## 1. The four layers

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 4 — Edits                                                         │
│   Ordered stack of structured operations the artist has applied         │
│   (insert loop, slide loop, dissolve loop, rotate quad, manual          │
│   pole placement, ...). Each op is reversible.                          │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 3 — Quad mesh                                                     │
│   Concrete output quads (positions + connectivity), each carrying       │
│   provenance back to a Layer 2 cell. Edits operate on this layer        │
│   and update Layer 4 atomically.                                        │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 2 — Quantization                                                  │
│   Integer arc counts per T-mesh boundary (from Bi-MDF min-cost flow).   │
│   Cheap to re-run when the artist changes the target quad budget.       │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 1 — Field                                                         │
│   Per-face odeco frame field (or, in P0: 4-RoSy angle per face).        │
│   Most expensive layer to compute. Cached aggressively.                 │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 0 — Input + constraints                                           │
│   Input mesh + symmetry plane + sketches + pins + density paint +       │
│   no-pole masks + patch anchors.                                        │
└─────────────────────────────────────────────────────────────────────────┘
```

Each layer:

* **Depends only on the layers below it** plus a small set of *parameters* (knobs the artist can scrub).
* Stores its full output in the `LiveSession`. Recomputation is *optional* and triggered only by an explicit `invalidate` call from a layer below.
* Knows how to recompute itself from cached inputs. There is no global `run_pipeline()` — each layer has a `recompute_if_dirty()`.

This means the artist's UI thread asks the LiveSession "give me the current quad mesh"; the session returns the cached Layer 3 if everything is clean, or quietly recomputes only the dirty layers.

---

## 2. The `LiveSession` data model

The whole tool revolves around one struct:

```forge
struct LiveSession {
    # ── Layer 0 — input + constraints ──────────────────────────
    input_mesh:       Mesh
    he:               HalfEdge          # built once at session open

    sketches:         list<Sketch>
    pins:             list<Pin>
    no_pole_masks:    list<Mask>
    density_mask:     int                # f32[n_faces], default 1.0 everywhere
    patch_anchors:    list<PatchAnchor>
    symmetry_plane:   Option<Plane>

    # ── Layer 1 — field ─────────────────────────────────────────
    field_dirty:      bool
    field:            Option<FieldSolution>
    field_iterations: int                # how many local-greedy passes have run

    # ── Layer 2 — quantization ──────────────────────────────────
    quant_dirty:      bool
    quant:            Option<Quantization>
    target_quads:     int

    # ── Layer 3 — quad mesh ─────────────────────────────────────
    quads_dirty:      bool
    quads:            Option<QuadMesh>
    quad_provenance:  int                # i32[n_quads] → Layer 2 cell id

    # ── Layer 4 — edits ─────────────────────────────────────────
    edits:            list<EditOp>       # ordered, replayable on each rebuild
    pinned_quads:     list<int>          # quad ids locked from re-solve

    # ── Logging / diagnostics ───────────────────────────────────
    last_field_time_ms:    int
    last_quant_time_ms:    int
    last_extract_time_ms:  int
}
```

Anything an artist tool needs lives on this struct. Anything the algorithm needs to recompute is reachable from it.

---

## 3. Cache invalidation rules

This is the contract that makes editability efficient. Each input has a precisely-defined effect on which layers go dirty.

| Action | Layer 0 | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
| --- | --- | --- | --- | --- | --- |
| Load new input mesh | rebuild | dirty | dirty | dirty | cleared |
| Toggle symmetry | unchanged | dirty | dirty | dirty | replayed |
| Add/remove sketch stroke | append | dirty *(local region only)* | dirty | dirty | replayed |
| Add/remove pin | append | dirty *(local region only)* | dirty | dirty | replayed |
| Edit density mask (paint) | edit in place | dirty (sizing depends on it) | dirty | dirty | replayed |
| Add/remove no-pole region | append | dirty *(local region only)* | dirty | dirty | replayed |
| Add/remove patch anchor | append | dirty *(local region only)* | dirty | dirty | replayed |
| **Change target_quads slider** | unchanged | **clean** | dirty | dirty | replayed |
| **Change Bi-MDF tuning param** | unchanged | clean | dirty | dirty | replayed |
| Insert / slide / dissolve loop (edit op) | unchanged | clean | clean | edit in place | append |
| Rotate quad / flip diagonal | unchanged | clean | clean | edit in place | append |
| Pin quad region for local re-solve | unchanged | dirty *(only outside pinned region)* | dirty | dirty *(only outside)* | replayed |
| Undo last edit (pop Layer 4) | unchanged | clean | clean | rebuild from Layer 3 cache | shorter |

The bold rows are the critical ones for the artist's "live scrubbing" workflow:

* **Drag target_quads slider** → only Layers 2–3 recompute. Bi-MDF is ~0.3s on a 200k-tri input. Update is sub-second.
* **Tiny field-affecting edit** → only the affected region in Layer 1 recomputes. Local greedy iteration is per-face, so a 5%-area region re-runs in ~5% of the time.
* **Pure topology edits** → no solver runs at all. Layer 4 op + Layer 3 patch in place.

---

## 4. Local-region invalidation

The "local re-solve" rules above are the secret to interactivity on large meshes. When a sketch is drawn over 500 faces of a 200k-tri input, we shouldn't re-smooth the entire field — only the 500 affected faces plus a few rings of boundary buffer.

Concrete algorithm:

```
on_constraint_added(constraint):
    affected_faces = constraint.touched_faces()
    buffer = grow_by_n_rings(affected_faces, n=8)   # diffusion buffer
    mark_field_dirty_in_region(buffer)
    mark_quant_fully_dirty()                        # quant is global
    mark_quads_fully_dirty()
```

The local greedy smoother iterates only over dirty faces, treating face-direction values from the buffer's ring-8 boundary as fixed. The boundary buffer absorbs the discontinuity so the global field remains smooth.

This is the same locality trick that Instant Meshes uses for its incremental retriangulation, but applied at the *field* level rather than the *quad* level — giving us editability without sacrificing field smoothness elsewhere.

---

## 5. Provenance tracking

Every quad in Layer 3 carries a `provenance_cell_id: i32` linking it back to a Layer 2 quantization cell.

This is what makes loop editing well-defined:

* **Insert loop** along a Layer 2 boundary B: subdivide every quad whose cell has B as one of its sides, then write the new pair of quads with appropriate provenance.
* **Slide loop**: edit the integer position of a Layer 2 boundary while keeping its identity, then push the geometric change into Layer 3.
* **Dissolve loop**: merge quads on either side, mark Layer 4 with the dissolve op, do *not* touch Layer 2.
* **Rotate quad**: just flip the quad's diagonal in Layer 3. No effect on lower layers.

When an *invalidation* forces Layer 3 to rebuild from Layer 2, the rebuilder walks Layer 4 in order and replays each edit on the freshly-extracted mesh. Edits that don't apply (because the underlying quad no longer exists) are skipped with a diagnostic.

---

## 6. The four edit operations (P0 set)

```forge
enum EditOp {
    InsertLoop    { cell_boundary_id: int }
    SlideLoop     { cell_boundary_id: int, integer_delta: int }
    DissolveLoop  { cell_boundary_id: int }
    RotateQuad    { quad_id: int }
}
```

All four are *structured*: they reference *boundaries and quads by stable id*, not by vertex position. This is why undo works: the op carries enough information to reapply itself on a re-extracted mesh.

The P1 set adds:

```forge
enum EditOp {
    ... (P0) ...
    PinRegion        { quad_ids: list<int> }
    UnpinRegion      { quad_ids: list<int> }
    ManualPole       { vertex_id: int, target_valence: int }
    SubdivideRegion  { quad_ids: list<int> }
    DecimateRegion   { quad_ids: list<int> }
}
```

---

## 7. Performance targets

Measured on a 200k-tri humanoid sculpt with the local-greedy odeco field, Bi-MDF quantization, and QEx extraction running cold:

| Operation | Target | Why feasible |
| --- | ---: | --- |
| Initial open + first auto-retopo | < 5s | Local greedy ≈ 1s, Bi-MDF ≈ 0.5s, extract ≈ 1s, polish ≈ 0.5s |
| Drag target_quads slider | < 0.6s | Field cached; only Bi-MDF + extract re-run |
| Paint density mask (then release) | < 1.5s | Local greedy in changed region + global Bi-MDF + extract |
| Add sketch stroke | < 1.5s | Same |
| Add patch anchor | < 0.5s | Same — patches are local prescribed singularities |
| Insert / slide / dissolve loop | < 0.1s | Layer 3 edit; no solver |
| Rotate quad | < 0.05s | Pure local edit |
| Undo last edit | < 0.05s | Pop the stack |
| Pin region + re-solve outside | < 2s | Local greedy on outside region; everything else cached |

Sub-second feedback on the slider and the topology edits is the differentiator. The artist must *feel* the response is live, not "press button, wait, look."

---

## 8. What this implies for module structure

```
src/
  session/
    session.fg                  ← LiveSession struct + recompute orchestration
    cache.fg                    ← per-layer dirty flags + invalidation rules
    provenance.fg               ← cell ↔ quad mapping + rebuild on Layer 3

  field/
    odeco.fg                    ← odeco frame field representation (P1)
    greedy.fg                   ← local greedy smoother (replaces eigsh solver)
    init.fg                     ← curvature-aligned initial field
    region.fg                   ← region-local solve with fixed-boundary input

  quant/
    bimdf.fg                    ← exact Bi-MDF (port libSatsuma core)
    tmesh.fg                    ← T-mesh layout from streamline arrangement

  extract/
    qex.fg                      ← integer-grid map extraction
    snap.fg                     ← quad emission with provenance

  edits/
    ops.fg                      ← EditOp enum + apply/undo per op
    insert_loop.fg
    slide_loop.fg
    dissolve_loop.fg
    rotate_quad.fg

  tools/                        ← UI bindings; one per artist action
    auto.fg
    target_slider.fg
    density_paint.fg
    sketch.fg
    pin.fg
    no_pole.fg
    patch_anchor.fg
```

`session/session.fg` is the only entry point UI code touches. Everything else is invoked indirectly via session methods like:

```forge
fn session_set_target_quads(s: LiveSession, target: int)
fn session_add_sketch(s: LiveSession, stroke: SketchStroke)
fn session_apply_edit(s: LiveSession, op: EditOp)
fn session_undo_last_edit(s: LiveSession)
fn session_get_quads(s: LiveSession) -> QuadMesh    # triggers recompute if dirty
```

---

## 9. Comparison: what existing tools cannot do

| Capability | ZRemesher | QuadRemesher | Quadriflow | Instant Meshes | **Meliora** |
| --- | :---: | :---: | :---: | :---: | :---: |
| Auto-retopo | ✓ | ✓ | ✓ | ✓ | ✓ |
| Live target-count slider | — | — | — | — | **✓** |
| Hard guide constraints | (soft) | (soft) | — | — | **✓** |
| Per-region density that tracks | (poor) | (poor) | — | — | **✓** |
| Anatomical pole placement | — | — | — | — | **✓** |
| Lock-and-resolve workflow | — | — | — | — | **✓** |
| Insert / slide / dissolve loop | — | — | — | — | **✓** |
| Undo individual edits | — | — | — | — | **✓** |
| Exact quad count | — | (approx) | — | — | **✓** |
| Quotient-surface symmetry | (mirror) | (mirror) | (broken) | — | **✓** |

The bottom 7 rows are direct consequences of the live-session architecture. Other tools cannot retrofit these without an architectural rewrite — which is exactly why we win.

---

## 10. Build phasing alignment

This document maps directly to the phasing in `MELIORA_RETOPO_FORGE_SPEC.md`:

* **Phase A** (3 months) — Layer 1 (odeco / local-greedy) + Layer 2 (Bi-MDF) + `LiveSession` skeleton + target-quad-count slider. Delivers auto-retopo + live face count control.
* **Phase B** (3 months) — Layer 3 (QEx extraction with provenance) + Layer 4 (insert/slide/dissolve/rotate). Delivers editable output.
* **Phase C** (3 months) — Hard holonomy constraints in Layer 1 + sketch / pin / density tools + region-local recompute. Beats ZRemesher and QuadRemesher on artist control.
* **Phase D** (3 months) — Anatomical rules + P3-SAM + Artisan-style UI polish. Beats them on workflow.

Each phase ships a usable tool — not a refactor toward something usable later.

---

## 11. Open design questions

1. **Field caching across mesh edits.** If the artist re-sculpts the input (which they might, in a "send to Meliora" → "fix something" → "send back" loop), the field is invalid. Should we attempt to *warm-start* from the previous field, or always go cold? Warm-start helps speed, but if the topology changed significantly it can also degrade quality. Recommended P0: always cold-start on input-mesh change.

2. **Layer 4 edits across re-solve.** If the artist locks 30 quads then changes density paint elsewhere, those 30 quads must be preserved exactly. The local-region solver respects pinned quad boundaries — but how do we handle the case where the new field implies a *different number* of arcs along the pinned-region boundary? Recommended P0: pinned quads override; the surrounding field accommodates via additional singularities.

3. **Provenance survival across local re-solve.** When part of Layer 2 re-runs, Layer 3's provenance ids for the affected cells become stale. Do we maintain a stable id namespace across re-solves, or accept that provenance is "best effort" after invalidation? Recommended P0: stable ids inside re-solved regions; new ids for cells that didn't exist before; Layer 4 edit replay handles the rest.

4. **Memory ceiling.** The LiveSession holds 4 layers of state for a potentially-large mesh. On a 1M-tri input, Layer 1 alone is ~8 MB (one frame per face), Layer 2 is small, Layer 3 ~2 MB. Total ~15 MB per open session. Comfortable for desktop, restrictive for headless CLI. Recommended P0: lazy-load Layer 3 if running headless without an active editor.

---

## 12. Non-goals

* **GPU-accelerated field solve.** Local greedy on CPU is fast enough for P0; GPU compute is a Phase C+ optimization.
* **Multi-mesh sessions.** One mesh per session in P0; multi-mesh comes from running multiple LiveSession instances side-by-side.
* **Distributed solve.** Single-process P0. If we hit machines where memory is the bottleneck we'll revisit, but not before.
* **Auto-discovery of patches.** Patches in P0 are user-placed. Auto-suggestion is P2.
