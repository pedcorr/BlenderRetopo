# Meliora Retopo

Hybrid semantic + field automatic retopology for Blender 4.x.
Implements the pipeline described in [`MELIORA_RETOPO_SPEC.md`](MELIORA_RETOPO_SPEC.md).

## Flow guides — sketch the edge flow

Auto-retopo like ZRemesher, plus manual flow control like RetopoSketch:
draw strokes directly on the sculpt and the quad flow follows them.

1. Pick the sculpt in the N-panel, switch to **QuadriFlow** mode.
2. Click **Draw** under *Flow Guides*. LMB-drag sketches a stroke on the
   surface (orbit freely with MMB while drawing); `Z`/`Backspace` removes
   the last stroke; `RMB`/`Esc` finishes.
3. Press **Remesh (Guided)**.

Guided remeshing runs the built-in cross-field solver
(`field_remesh.py`): every vertex within *Guide Radius* of a stroke has
its 4-RoSy orientation pinned to the stroke tangent (nearest stroke
wins), and the Jacobi smoother propagates that alignment across the
surface — so edge loops turn to follow the sketch. Sharp-edge
constraints still apply; explicit strokes override them where they
overlap. *Guide Radius = 0* picks 1.5× the expected quad size
automatically.

With **Exact Snap** enabled (the default), a post-pass turns each
stroke into a literal edge path: the extracted quad mesh's nearest
edge chain is found by a greedy monotone walk along the stroke
(single-chain, so parallel loops never collapse together), those
vertices are snapped onto the stroke polyline, and their 1-ring
neighbours are Laplacian-relaxed to absorb the distortion before the
final shrinkwrap. Disable it for a softer, flow-only influence.

Strokes are stored in the scene (they survive save/reload), drawn as
orange overlays, and capped/validated on load (`guides.py`). The plain
**Remesh** button still uses Blender's native QuadriFlow, which ignores
guides but is the more battle-tested solver when you don't need flow
control.

## Blender version support

| Blender | Status | Python | Install path |
| --- | --- | --- | --- |
| 4.0 – 4.1 | Works | 3.11 | Legacy *Install from Disk* (uses `bl_info`) |
| 4.2 LTS | Works | 3.11 | Extensions or legacy |
| 4.5 LTS | Tested | 3.11 | Extensions (via `blender_manifest.toml`) |
| 5.0 | Works | 3.11 | Extensions only |
| 5.1+ | Works | 3.13 | Extensions only |

All cross-version differences live in `meliora_retopo/compat.py` —
`apply_modifier`, `merge_by_distance`, `join_objects`, etc. wrap the
APIs that changed between 4.x and 5.x (`temp_override`, the
`merge` vs `remove_doubles` rename, GPU builtin shader names).

## Install

1. Zip the `meliora_retopo/` directory.
2. Blender > Edit > Preferences > Add-ons > Install from Disk... > pick the zip.
   * On 4.2+, this routes through the Extensions system via
     `blender_manifest.toml`.
   * On 4.0/4.1, the legacy `bl_info` dict is used as a fallback.
3. Enable **Mesh: Meliora Retopo** (or pin via the Extensions tab).
4. View3D > N-panel > **Meliora Retopo**.

## Generate the library

The addon ships without `.blend` files (Blender is required to build them).
Run the bundled scripts inside Blender's Scripting workspace:

```
scripts/generate_patches.py   # builds the minimum-viable patch set
scripts/import_template.py    # convert a source mesh into a library entry
```

Edit `LIBRARY_ROOT` / `OUTPUT_DIR` at the top of each script first.

## Security model

The addon loads `.json` descriptors and appends `.blend` files based on a
user-configured library directory. All file I/O is gated by
`meliora_retopo/security.py`:

* **Sandbox root** — `library_path` is resolved to an absolute, real
  directory once. Every subsequent path must lie under that root,
  with symlinks resolved before comparison.
* **JSON schema validation** — descriptors are size-capped (64 KiB by
  default) and validated against a strict per-category schema before
  the loader hands them to the rest of the pipeline.
* **Blend append guard** — `bpy.data.libraries.load` is only ever
  called via `library.append_template`, which re-validates the path
  inside the sandbox.
* **Audit log** — every load, override, and unresolvable seam is
  written to `meliora_retopo/logs/meliora_retopo.log` (rotating).

If you ship a library, ship it relative to the addon directory and let
the default `library_path` pick it up. Avoid pointing the addon at
arbitrary directories on disk.

## Architecture

```
meliora_retopo/
├── __init__.py           — addon registration, PropertyGroup
├── constants.py          — all thresholds and security limits
├── logging_setup.py      — rotating audit log + module loggers
├── security.py           — sandboxing, JSON schema validation, blend guard
├── pipeline_state.py     — pause/resume checkpoint serialization
├── normalize.py          — outward normals + transform apply
├── sampler.py            — per-face sampling + vertex-group voting
├── coverage.py           — Fibonacci sphere + blind-spot resolution
├── field.py              — transport frames, cross-field, curvature, sharp edges
├── field_remesh.py       — cross-field quad remesher (guided remesh backend)
├── guides.py             — flow guide strokes: resampling, field constraints

├── classifier.py         — PartStats + primitive type
├── medial.py             — curved spine + bend points
├── library.py            — sandboxed loader + append guard
├── manifest.py           — name/geometry/primitive cascade
├── deformer.py           — align + curve deform + transport rotation + shrinkwrap
├── seam.py               — seam graph builder
├── patch_solver.py       — BFS chain + local cross-field orientation
├── stitcher.py           — patch placement + system-wide finalize
└── ui/
    ├── operators.py      — all bpy.types.Operator subclasses
    ├── overlays.py       — confidence color overlays
    └── panel.py          — N-panel layout
```

## Tests

The pure-Python modules (`field`, `guides`, `patch_solver`, `security`) ship with
a pytest suite that runs without Blender:

```
pip install pytest numpy
pytest tests/
```

A small `mathutils` shim in `tests/conftest.py` provides the `Vector`
and `Quaternion` surface area the pipeline math needs.

## Notes for users coming from the spec

A few small improvements over the literal spec, documented for review:

* `get_boundary_edge_count` counts edges (both endpoints in the
  boundary vertex group) instead of vertices. Equivalent for a closed
  ring; correct for an open one.
* `verify_coverage` is vectorized with numpy — single matmul instead
  of an O(samples × scanners) Python loop.
* `apply_transport_frame_rotation` rebuilds vertex positions as
  `frame_origin + Δlocal` so the cross section is preserved while the
  frame rotation aligns it. The spec's literal listing would have
  collapsed cross-sections to the spine.
* `extract_boundary_edge_directions` and `sharp_edge_flow_directions`
  index faces by canonical edge tuples instead of `hash(edge.key)` —
  avoids hash collisions on large meshes.
* `append_template` snapshots the object set pre-load and picks the
  new addition, so name collisions with pre-existing objects don't
  silently return the wrong template.

## License

CC0 for code and bundled patch generators. Library templates inherit
their source mesh license — see `MELIORA_RETOPO_SPEC.md` § 19.
