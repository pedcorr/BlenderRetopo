"""All ``bpy.types.Operator`` subclasses for Meliora Retopo.

Operators are the *only* place we touch ``self.report`` — every other
module emits structured log records via ``logging_setup.get_logger``.
Each operator wraps its pipeline work in try/except and converts
``SecurityError`` and unexpected exceptions into ``{'ERROR'}`` reports
so the artist sees a meaningful message in Blender's status bar
instead of a stack trace in the system console.

Long operations call ``window_manager.progress_*`` so the cursor
shows a percentage during the heavy lifting steps.
"""

from __future__ import annotations

import os

import bpy  # type: ignore
from bpy.props import BoolProperty, StringProperty  # type: ignore
from bpy.types import Operator  # type: ignore

from .. import (
    constants,
    coverage,
    deformer,
    guides as guides_mod,
    library as library_mod,
    loop_finder,
    manifest as manifest_mod,
    normalize,
    patch_injector,
    patch_solver,
    pipeline_state,
    sampler,
    seam,
    semantic_detector,
    stitcher,
)
from ..compat import ensure_object_mode
from ..logging_setup import get_logger
from ..security import SecurityError

_log = get_logger("ui.operators")


# Cached per-scene runtime state. Operators read from / write to here
# rather than poking the scene properties dict directly, so the schema
# of in-flight data is owned by one module.
_RUNTIME: dict[str, dict] = {}


# ---------------------------------------------------------------------------
# Field-remesh post-processing helpers
# ---------------------------------------------------------------------------


def _extract_boundary_loops(bm):
    """Return a list of (edge_index_list, centroid) for each boundary loop.

    A boundary loop is a connected component of edges that have fewer than
    two adjacent faces.  Period-jump singularity seams produce matched pairs
    of such loops — one on each side of the seam.
    """
    from mathutils import Vector  # type: ignore

    boundary_set = {e.index for e in bm.edges if len(e.link_faces) < 2}
    visited: set = set()
    loops = []

    for start in boundary_set:
        if start in visited:
            continue
        # BFS over connected boundary edges
        loop: list = []
        queue = [start]
        visited.add(start)
        while queue:
            eidx = queue.pop()
            loop.append(eidx)
            for vert in bm.edges[eidx].verts:
                for e in vert.link_edges:
                    if e.index in boundary_set and e.index not in visited:
                        visited.add(e.index)
                        queue.append(e.index)

        # Centroid of all vertices in this loop
        vset = {v.index for eidx in loop for v in bm.edges[eidx].verts}
        c = Vector((0.0, 0.0, 0.0))
        for vidx in vset:
            c += bm.verts[vidx].co
        c /= max(len(vset), 1)
        loops.append((loop, c))

    return loops


def _bridge_matching_boundary_loops(obj, mean_edge: float) -> int:
    """Find paired boundary loops and bridge each pair with an all-quad strip.

    Two loops are considered a pair when they have the same edge count and
    their centroids are within 3× mean_edge of each other.  This heuristic
    correctly identifies the two halves of a period-jump singularity seam
    in virtually all practical cases.

    Returns the number of pairs successfully bridged.
    """
    import bmesh  # type: ignore

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    loops = _extract_boundary_loops(bm)
    if not loops:
        bm.free()
        return 0

    proximity_thresh = mean_edge * 3.0
    used: set = set()
    n_bridged = 0

    for i, (loop_i, center_i) in enumerate(loops):
        if i in used:
            continue
        best_j, best_dist = None, float("inf")
        for j, (loop_j, center_j) in enumerate(loops):
            if j <= i or j in used or len(loop_i) != len(loop_j):
                continue
            dist = (center_i - center_j).length
            if dist < proximity_thresh and dist < best_dist:
                best_dist, best_j = dist, j

        if best_j is None:
            continue

        edges_i = [bm.edges[eidx] for eidx in loop_i]
        edges_j = [bm.edges[eidx] for eidx in loops[best_j][0]]
        try:
            bmesh.ops.bridge_loops(
                bm,
                edges=edges_i + edges_j,
                use_pairs=False,
                use_cyclic=False,
                use_merge=False,
                merge_factor=0,
                twist_offset=0,
            )
            used.add(i)
            used.add(best_j)
            n_bridged += 1
        except Exception as exc:
            _log.debug("bridge_loops skipped for loop pair (%d,%d): %s", i, best_j, exc)

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return n_bridged


def _get_runtime(scene) -> dict:
    return _RUNTIME.setdefault(scene.name, {})


# ---------------------------------------------------------------------------
# Guide stroke storage — runtime list + JSON persistence in the scene
# ---------------------------------------------------------------------------


def get_guide_strokes(scene) -> list:
    """Committed guide strokes for ``scene`` (world-space point lists).

    Lazily rehydrated from the scene's JSON property so strokes survive
    a file save/reload and an addon re-register.
    """
    rt = _get_runtime(scene)
    strokes = rt.get("guide_strokes")
    if strokes is None:
        props = getattr(scene, "meliora_retopo", None)
        strokes = guides_mod.strokes_from_json(
            props.guide_strokes_json if props else "[]"
        )
        rt["guide_strokes"] = strokes
    return strokes


def set_guide_strokes(scene, strokes: list) -> None:
    rt = _get_runtime(scene)
    rt["guide_strokes"] = strokes
    props = getattr(scene, "meliora_retopo", None)
    if props is not None:
        props.guide_strokes_json = guides_mod.strokes_to_json(strokes)


def _props(context):
    return context.scene.meliora_retopo


def _report_error(self, exc: Exception, prefix: str) -> set:
    msg = f"{prefix}: {exc}"
    _log.error(msg, exc_info=True)
    self.report({"ERROR"}, msg)
    return {"CANCELLED"}


# ---------------------------------------------------------------------------
# meliora.analyze_mesh
# ---------------------------------------------------------------------------


class MELIORA_OT_analyze_mesh(Operator):
    """Run normalize → sample → coverage → manifest."""

    bl_idname = "meliora.analyze_mesh"
    bl_label = "Analyze Mesh"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = context.scene.meliora_retopo
        return props.sculpt_object is not None and props.sculpt_object.type == "MESH"

    def execute(self, context):
        props = _props(context)
        sculpt = props.sculpt_object
        wm = context.window_manager

        try:
            ensure_object_mode()
            wm.progress_begin(0, 100)
            wm.progress_update(5)
            normalize.ensure_correct_normals(sculpt)
            normalize.apply_transform(sculpt)

            wm.progress_update(20)
            samples = sampler.sample_from_face_normals(sculpt)
            sampler.assign_parts_to_samples(sculpt, samples)

            wm.progress_update(45)
            coverage.run_coverage_pass(sculpt, samples, props.raycast_positions)

            wm.progress_update(65)
            library = library_mod.load_library(props.library_path)

            wm.progress_update(85)
            mf = manifest_mod.build_manifest(sculpt, samples, library)

            runtime = _get_runtime(context.scene)
            runtime["library"] = library
            runtime["samples"] = samples
            runtime["manifest"] = mf

            pipeline_state.save_checkpoint(
                context.scene,
                "analyze",
                {
                    "sample_count": len(samples),
                    "manifest_keys": sorted(mf.keys()),
                    "library_root": library_mod.library_sandbox_root(library),
                },
            )
            wm.progress_update(100)
            self.report({"INFO"}, f"Analyzed: {len(mf)} parts, {len(samples)} samples.")
            return {"FINISHED"}

        except SecurityError as exc:
            return _report_error(self, exc, "Security error during analyze")
        except Exception as exc:  # pragma: no cover — surfaced to user
            return _report_error(self, exc, "Analyze failed")
        finally:
            wm.progress_end()


# ---------------------------------------------------------------------------
# meliora.build_retopo
# ---------------------------------------------------------------------------


class MELIORA_OT_build_retopo(Operator):
    """Place templates, build seam graph, solve patches, place patches."""

    bl_idname = "meliora.build_retopo"
    bl_label = "Build Retopo"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        rt = _RUNTIME.get(context.scene.name) or {}
        return bool(rt.get("manifest")) and bool(rt.get("library"))

    def execute(self, context):
        props = _props(context)
        sculpt = props.sculpt_object
        runtime = _get_runtime(context.scene)
        library = runtime.get("library")
        mf = runtime.get("manifest")
        samples = runtime.get("samples", [])

        wm = context.window_manager
        placed_objects: dict = {}
        patch_objects: list = []

        try:
            ensure_object_mode()
            wm.progress_begin(0, 100)
            sandbox_root = library_mod.library_sandbox_root(library)
            total = max(1, len(mf))

            for i, (part_name, entry) in enumerate(mf.items()):
                wm.progress_update(int(60 * (i / total)))
                if not entry.template_id:
                    _log.warning("Part '%s' has no template; skipping.", part_name)
                    continue
                desc = library.get(entry.template_id)
                if not desc:
                    _log.warning("Template '%s' missing from library.", entry.template_id)
                    continue
                try:
                    template_obj = library_mod.append_template(
                        desc["_blend_path"], entry.template_id, sandbox_root
                    )
                except Exception as exc:
                    _log.error("Append failed for '%s': %s", entry.template_id, exc)
                    continue
                try:
                    deformer.place_part(template_obj, entry, sculpt)
                    placed_objects[part_name] = template_obj
                except Exception as exc:
                    _log.error("place_part failed for '%s': %s", part_name, exc)
                    continue

            wm.progress_update(70)
            seam_graph = seam.build_seam_graph(mf, library, placed_objects, samples)
            patch_solver.solve_all_seams(seam_graph, library)

            wm.progress_update(85)
            for s in seam_graph.seams:
                if s.state.value != "filled":
                    continue
                if not s.patch_chain and s.node_b is not None:
                    pass  # ring gap bridged in finalize_retopo via bridge_loops
                else:
                    patch_objects.extend(
                        stitcher.place_patch_chain(s, seam_graph, library, sandbox_root, sculpt)
                    )

            runtime["placed_objects"] = placed_objects
            runtime["patch_objects"] = patch_objects
            runtime["seam_graph"] = seam_graph

            unresolved = sum(1 for s in seam_graph.seams if s.state.value == "unresolvable")
            msg = f"Built {len(placed_objects)} parts, {len(patch_objects)} patches"
            if unresolved:
                msg += f"; {unresolved} seam(s) UNRESOLVED — see panel."
                self.report({"WARNING"}, msg)
            else:
                self.report({"INFO"}, msg)
            wm.progress_update(100)
            return {"FINISHED"}

        except SecurityError as exc:
            return _report_error(self, exc, "Security error during build")
        except Exception as exc:  # pragma: no cover
            return _report_error(self, exc, "Build failed")
        finally:
            wm.progress_end()


# ---------------------------------------------------------------------------
# meliora.finalize
# ---------------------------------------------------------------------------


class MELIORA_OT_finalize(Operator):
    """Join all retopo pieces, system-wide shrinkwrap, merge by distance."""

    bl_idname = "meliora.finalize"
    bl_label = "Finalize"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        rt = _RUNTIME.get(context.scene.name) or {}
        return bool(rt.get("placed_objects"))

    def execute(self, context):
        props = _props(context)
        runtime = _get_runtime(context.scene)
        seam_graph = runtime.get("seam_graph")
        patch_objects = runtime.get("patch_objects", [])

        try:
            ensure_object_mode()
            retopo_obj = stitcher.finalize_retopo(
                seam_graph, patch_objects, props.sculpt_object, props.merge_distance
            )
            self.report({"INFO"}, f"Finalized: '{retopo_obj.name}'.")
            return {"FINISHED"}
        except Exception as exc:  # pragma: no cover
            return _report_error(self, exc, "Finalize failed")


# ---------------------------------------------------------------------------
# meliora.override_template
# ---------------------------------------------------------------------------


class MELIORA_OT_override_template(Operator):
    """Replace the template selected for one manifest entry."""

    bl_idname = "meliora.override_template"
    bl_label = "Override Template"

    part_name: StringProperty()
    new_template_id: StringProperty()

    def execute(self, context):
        runtime = _get_runtime(context.scene)
        mf = runtime.get("manifest") or {}
        library = runtime.get("library") or {}

        entry = mf.get(self.part_name)
        if not entry:
            self.report({"ERROR"}, f"Unknown part: {self.part_name}")
            return {"CANCELLED"}
        if self.new_template_id not in library:
            self.report({"ERROR"}, f"Unknown template id: {self.new_template_id}")
            return {"CANCELLED"}

        entry.template_id = self.new_template_id
        entry.match_type = "override"
        entry.confidence = "high"
        entry.flagged = False
        entry.flag_reason = ""
        self.report({"INFO"}, f"'{self.part_name}' → {self.new_template_id}")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# meliora.override_patch
# ---------------------------------------------------------------------------


class MELIORA_OT_override_patch(Operator):
    """Replace the patch chain for one seam."""

    bl_idname = "meliora.override_patch"
    bl_label = "Override Patch"

    seam_id: StringProperty()
    new_chain_csv: StringProperty()

    def execute(self, context):
        runtime = _get_runtime(context.scene)
        graph = runtime.get("seam_graph")
        library = runtime.get("library") or {}
        if graph is None:
            self.report({"ERROR"}, "Seam graph not built yet.")
            return {"CANCELLED"}
        seam_obj = next((s for s in graph.seams if s.seam_id == self.seam_id), None)
        if seam_obj is None:
            self.report({"ERROR"}, f"Unknown seam: {self.seam_id}")
            return {"CANCELLED"}

        new_chain = [pid.strip() for pid in self.new_chain_csv.split(",") if pid.strip()]
        for pid in new_chain:
            if pid not in library:
                self.report({"ERROR"}, f"Unknown patch in chain: {pid}")
                return {"CANCELLED"}
        from ..seam import SeamState

        seam_obj.patch_chain = new_chain
        seam_obj.state = SeamState.FILLED
        self.report({"INFO"}, f"Seam '{self.seam_id}' chain overridden ({len(new_chain)} patches).")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# meliora.rerun_part
# ---------------------------------------------------------------------------


class MELIORA_OT_rerun_part(Operator):
    """Re-run analyze + place for one part only."""

    bl_idname = "meliora.rerun_part"
    bl_label = "Re-run Part"

    part_name: StringProperty()

    def execute(self, context):
        props = _props(context)
        runtime = _get_runtime(context.scene)
        mf = runtime.get("manifest") or {}
        library = runtime.get("library") or {}
        entry = mf.get(self.part_name)
        if not entry:
            self.report({"ERROR"}, f"Unknown part: {self.part_name}")
            return {"CANCELLED"}

        placed_objects: dict = runtime.setdefault("placed_objects", {})

        # Remove the previously placed object so we don't double-place.
        existing = placed_objects.pop(self.part_name, None)
        if existing is not None and existing.name in bpy.data.objects:
            bpy.data.objects.remove(existing, do_unlink=True)

        try:
            desc = library.get(entry.template_id)
            if not desc:
                self.report({"ERROR"}, f"Template '{entry.template_id}' not in library.")
                return {"CANCELLED"}
            sandbox_root = library_mod.library_sandbox_root(library)
            template_obj = library_mod.append_template(
                desc["_blend_path"], entry.template_id, sandbox_root
            )
            deformer.place_part(template_obj, entry, props.sculpt_object)
            placed_objects[self.part_name] = template_obj
            self.report({"INFO"}, f"Re-placed '{self.part_name}'.")
            return {"FINISHED"}
        except Exception as exc:  # pragma: no cover
            return _report_error(self, exc, f"Re-run failed for {self.part_name}")


# ---------------------------------------------------------------------------
# meliora.toggle_mirror
# ---------------------------------------------------------------------------


class MELIORA_OT_toggle_mirror(Operator):
    """Toggle ``use_mirror`` on one manifest entry."""

    bl_idname = "meliora.toggle_mirror"
    bl_label = "Toggle Mirror"

    part_name: StringProperty()

    def execute(self, context):
        runtime = _get_runtime(context.scene)
        mf = runtime.get("manifest") or {}
        entry = mf.get(self.part_name)
        if not entry:
            self.report({"ERROR"}, f"Unknown part: {self.part_name}")
            return {"CANCELLED"}
        if not entry.mirror_candidate:
            self.report({"WARNING"}, f"No mirror candidate for '{self.part_name}'.")
            return {"CANCELLED"}
        entry.use_mirror = not entry.use_mirror
        self.report({"INFO"}, f"use_mirror[{self.part_name}] = {entry.use_mirror}")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# meliora.validate_library
# ---------------------------------------------------------------------------


class MELIORA_OT_validate_library(Operator):
    """Walk the library and confirm every stitch target resolves."""

    bl_idname = "meliora.validate_library"
    bl_label = "Validate Library"

    def execute(self, context):
        props = _props(context)
        try:
            library = library_mod.load_library(props.library_path)
        except SecurityError as exc:
            return _report_error(self, exc, "Library load")

        unresolved: list[str] = []
        for tid, desc in library_mod.iter_library_entries(library):
            for bound_key, targets in (desc.get("stitch_targets") or {}).items():
                for target in targets:
                    if target not in library:
                        unresolved.append(f"{tid}.{bound_key} → {target}")

        if unresolved:
            self.report({"WARNING"}, f"{len(unresolved)} unresolved stitch targets — see log.")
            for line in unresolved:
                _log.warning("Unresolved: %s", line)
        else:
            self.report({"INFO"}, "Library validated; all stitch targets resolve.")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# meliora.quadriflow_remesh  — QuadriFlow mode
# ---------------------------------------------------------------------------


class MELIORA_OT_quadriflow_remesh(Operator):
    """Remesh the sculpt with Blender's QuadriFlow solver.

    Works on any mesh — no vertex groups required.  QuadriFlow computes a
    smooth cross-field aligned to surface curvature and generates an
    all-quad mesh at the requested face count.  Optional Catmull-Clark
    subdivision polishes the result to the desired detail level.
    """

    bl_idname = "meliora.quadriflow_remesh"
    bl_label = "Remesh (QuadriFlow)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = context.scene.meliora_retopo
        return (
            props.sculpt_object is not None
            and props.sculpt_object.type == "MESH"
        )

    def execute(self, context):
        props = _props(context)
        sculpt = props.sculpt_object
        wm = context.window_manager

        try:
            ensure_object_mode()
            wm.progress_begin(0, 100)
            wm.progress_update(5)

            # Duplicate — QuadriFlow operates in-place on the active object.
            bpy.ops.object.select_all(action="DESELECT")
            sculpt.select_set(True)
            context.view_layer.objects.active = sculpt
            bpy.ops.object.duplicate(linked=False)
            retopo_obj = context.active_object
            retopo_obj.name = "MelioraRetopo_Result"

            # Apply modifiers so QuadriFlow sees the final mesh.
            for mod in list(retopo_obj.modifiers):
                try:
                    bpy.ops.object.modifier_apply(modifier=mod.name)
                except Exception:
                    retopo_obj.modifiers.remove(mod)

            wm.progress_update(15)

            # --- Primary remesh: Blender's native QuadriFlow ---
            # QuadriFlow solves the mixed-integer parameterization correctly
            # (period jumps handled via minimum-cost flow) and gives full
            # surface coverage.  Our custom orientation field adds sharp-edge
            # alignment on top in post-processing.
            bpy.ops.object.quadriflow_remesh(target_faces=props.target_faces)

            wm.progress_update(60)
            import bmesh as _bm2, numpy as _np, collections as _col

            # --- Post-process: merge near-coincident verts ---
            _bm = _bm2.new()
            _bm.from_mesh(retopo_obj.data)
            _bm.verts.ensure_lookup_table()
            _bm.edges.ensure_lookup_table()

            _bm2.ops.remove_doubles(_bm, verts=list(_bm.verts), dist=1e-5)

            _interior_edges = [e for e in _bm.edges if len(e.link_faces) == 2]
            _mean_edge = (
                float(_np.mean([e.calc_length() for e in _interior_edges[:500]]))
                if _interior_edges else 0.05
            )
            _boundary_verts = [v for v in _bm.verts
                               if any(len(e.link_faces) < 2 for e in v.link_edges)]
            if _boundary_verts:
                _bm2.ops.remove_doubles(
                    _bm, verts=_boundary_verts,
                    dist=float(min(_mean_edge * 0.4, 0.1)),
                )
            _bm.to_mesh(retopo_obj.data)
            _bm.free()
            retopo_obj.data.update()

            wm.progress_update(75)

            # --- Post-process: bridge open seam loops ---
            # Open edges on closed meshes come from QuadriFlow's seam cut.
            # Open edges on open meshes come from the sculpt boundary.
            # Bridge matched pairs (same loop size, close centroids) with quads.
            _n_bridged = _bridge_matching_boundary_loops(retopo_obj, _mean_edge)
            if _n_bridged:
                _log.info("Bridged %d boundary loop pair(s).", _n_bridged)

            wm.progress_update(85)

            # --- Optional Catmull-Clark subdivision ---
            if props.subdivisions > 0:
                mod = retopo_obj.modifiers.new("MelioraSubdiv", "SUBSURF")
                mod.levels = props.subdivisions
                mod.render_levels = props.subdivisions
                mod.subdivision_type = "CATMULL_CLARK"
                bpy.ops.object.modifier_apply(modifier=mod.name)

            wm.progress_update(95)

            # --- Metrics ---
            _bm_r = _bm2.new()
            _bm_r.from_mesh(retopo_obj.data)
            open_edges = sum(1 for e in _bm_r.edges if len(e.link_faces) < 2)
            nm_verts   = sum(1 for v in _bm_r.verts if not v.is_manifold)
            face_types = dict(_col.Counter(len(f.verts) for f in _bm_r.faces))
            _bm_r.free()

            n_faces = len(retopo_obj.data.polygons)
            level = "INFO" if open_edges == 0 else "WARNING"
            msg = (
                f"Remesh: {n_faces} faces {face_types}, "
                f"{open_edges} open edges, {nm_verts} NM verts."
            )
            self.report({level}, msg)
            wm.progress_update(100)
            return {"FINISHED"}

        except Exception as exc:
            return _report_error(self, exc, "Remesh failed")
        finally:
            wm.progress_end()


# ---------------------------------------------------------------------------
# meliora.inject_semantic_patches
# ---------------------------------------------------------------------------


class MELIORA_OT_inject_semantic_patches(Operator):
    """Detect semantic boundaries and inject topology patches into the QuadriFlow result.

    Runs on the active MelioraRetopo_Result mesh:
    - Detects joint rings, concavity zones, and limb caps on the sculpt.
    - For each joint: marks the nearest straddling edge loop with crease=1 (preserves quads).
    - For each eye socket / mouth: creates a hole and appends a library patch if available.
      Disabled by default — enable 'Inject Eye/Mouth' for humanoid meshes only.
    - For each limb cap: appends a cap patch from the library if available.
    """

    bl_idname = "meliora.inject_semantic_patches"
    bl_label = "Inject Patches"
    bl_options = {"REGISTER", "UNDO"}

    inject_concavities: BoolProperty(  # type: ignore[valid-type]
        name="Inject Eye/Mouth",
        description=(
            "Enable eye socket and mouth hole injection. "
            "Disable for non-humanoid meshes — concavity detection has no anatomical "
            "context and may fire on body hollows instead of facial features."
        ),
        default=False,
    )

    @classmethod
    def poll(cls, context):
        props = context.scene.meliora_retopo
        retopo = bpy.data.objects.get("MelioraRetopo_Result")
        return (
            props.sculpt_object is not None
            and props.sculpt_object.type == "MESH"
            and retopo is not None
        )

    def execute(self, context):
        import bmesh as _bm

        props = _props(context)
        sculpt = props.sculpt_object
        retopo_obj = bpy.data.objects.get("MelioraRetopo_Result")
        if retopo_obj is None:
            self.report({"ERROR"}, "MelioraRetopo_Result not found — run Remesh first.")
            return {"CANCELLED"}

        runtime = _get_runtime(context.scene)
        library = runtime.get("library") or {}
        if not library:
            try:
                library = library_mod.load_library(props.library_path)
                runtime["library"] = library
            except Exception:
                library = {}
        sandbox_root = library_mod.library_sandbox_root(library) if library else ""

        wm = context.window_manager
        try:
            ensure_object_mode()
            wm.progress_begin(0, 100)
            wm.progress_update(10)

            zones = semantic_detector.detect_semantic_zones(sculpt)
            if not zones:
                self.report({"WARNING"}, "No semantic zones detected on sculpt.")
                return {"FINISHED"}

            wm.progress_update(30)
            mw_inv = retopo_obj.matrix_world.inverted()
            n_injected = 0

            # Snapshot existing objects so we can find newly appended patches.
            objects_before = set(bpy.data.objects.keys())

            for i, zone in enumerate(zones):
                wm.progress_update(30 + int(50 * (i / len(zones))))

                # Re-build bmesh for loop detection after each mutation
                bm = _bm.new()
                bm.from_mesh(retopo_obj.data)
                bm.edges.ensure_lookup_table()
                bm.verts.ensure_lookup_table()
                loop = loop_finder.find_loop_at_zone(bm, zone, mw_inv)
                bm.free()

                ok = patch_injector.inject_at_zone(
                    retopo_obj, zone, loop, library, sandbox_root, sculpt,
                    inject_concavities=self.inject_concavities,
                )
                if ok:
                    n_injected += 1

            wm.progress_update(80)

            # Join any newly appended patch objects into retopo_obj, then
            # merge-by-distance to close the welded seams.
            new_objs = [
                bpy.data.objects[n] for n in bpy.data.objects.keys()
                if n not in objects_before and n != retopo_obj.name
                and bpy.data.objects[n].type == "MESH"
            ]
            # Join patches one at a time and weld each inlet ring individually.
            # Doing all joins + one weld at the end causes cross-zone contamination
            # in the targetmap when weld_verts processes all 3×8 pairs at once.
            import bmesh as _bmesh
            from collections import defaultdict as _dd

            def _weld_inlet_ring(obj):
                """Join one patch into retopo_obj and close its inlet seam."""
                bpy.ops.object.select_all(action="DESELECT")
                obj.select_set(True)
                retopo_obj.select_set(True)
                context.view_layer.objects.active = retopo_obj
                bpy.ops.object.join()

                # Merge co-located vert pairs at floating-point epsilon.
                # _append_and_weld_patch snaps each inlet ring vert to its exact
                # hole-boundary vert position.  remove_doubles at 1e-6 merges
                # ONLY those exact coincidences.  Vertex groups are NOT used
                # because some patches (e.g. mouth_loop_8) have BOUND_inlet
                # incorrectly assigned, mixing boundary and interior verts.
                bm_f = _bm.new()
                bm_f.from_mesh(retopo_obj.data)
                bm_f.verts.ensure_lookup_table()
                _bmesh.ops.remove_doubles(
                    bm_f, verts=list(bm_f.verts), dist=1e-6
                )
                bm_f.to_mesh(retopo_obj.data)
                bm_f.free()
                retopo_obj.data.update()

            if new_objs:
                for patch_obj in new_objs:
                    _weld_inlet_ring(patch_obj)

                # Shrinkwrap: snap outlet ring verts (and patch interior) onto
                # the sculpt surface.  The retopo verts are already on the surface
                # from QuadriFlow; only the newly injected patch verts move.
                sw = retopo_obj.modifiers.new("_MelioraInjectSnap", "SHRINKWRAP")
                sw.target = sculpt
                sw.wrap_method = "NEAREST_SURFACEPOINT"
                sw.offset = 0.0
                try:
                    bpy.ops.object.modifier_apply(modifier=sw.name)
                except Exception:
                    retopo_obj.modifiers.remove(sw)

            wm.progress_update(100)

            # Final mesh stats for the report
            bm_r = _bm.new()
            bm_r.from_mesh(retopo_obj.data)
            open_e = sum(1 for e in bm_r.edges if len(e.link_faces) < 2)
            nm_v   = sum(1 for v in bm_r.verts if not v.is_manifold)
            n_face = len(bm_r.faces)
            bm_r.free()

            patch_note = f", {len(new_objs)} patch(es) welded" if new_objs else ""
            msg = (
                f"Injected {n_injected}/{len(zones)} zones{patch_note}. "
                f"{n_face} faces, {open_e} open edges, {nm_v} NM verts."
            )
            level = "INFO" if n_injected > 0 else "WARNING"
            self.report({level}, msg)
            return {"FINISHED"}

        except SecurityError as exc:
            return _report_error(self, exc, "Security error during injection")
        except Exception as exc:
            return _report_error(self, exc, "Patch injection failed")
        finally:
            wm.progress_end()


# ---------------------------------------------------------------------------
# meliora.bridge_open_loops
# ---------------------------------------------------------------------------


class MELIORA_OT_bridge_open_loops(Operator):
    """Bridge matching pairs of open boundary loops left after patch injection.

    Scans MelioraRetopo_Result for open boundary loops of equal edge count
    whose centroids are within 'Bridge Dist' of each other, then connects
    each pair with a quad strip using bridge_loops.  Loops from eye/mouth
    outlet rings that are far apart are left untouched.

    Uses the 'patches/transition' library entry when available so that the
    bridging strip is welded via the canonical patch geometry; otherwise falls
    back to a direct bmesh bridge_loops call.
    """

    bl_idname = "meliora.bridge_open_loops"
    bl_label = "Bridge Pairs"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        retopo = bpy.data.objects.get("MelioraRetopo_Result")
        return (
            context.scene.meliora_retopo.sculpt_object is not None
            and retopo is not None
        )

    def execute(self, context):
        import bmesh as _bm2
        from mathutils import Vector as _Vec

        props   = _props(context)
        retopo  = bpy.data.objects.get("MelioraRetopo_Result")
        thresh  = props.bridge_threshold

        ensure_object_mode()
        bm = _bm2.new()
        bm.from_mesh(retopo.data)
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()

        # Collect boundary loops.
        bi = {e.index for e in bm.edges if len(e.link_faces) < 2}
        visited: set = set(); loop_data: list = []
        for start in bi:
            if start in visited:
                continue
            lp: list = []; q = [start]
            while q:
                ei = q.pop()
                if ei in visited:
                    continue
                visited.add(ei); lp.append(ei)
                for v in bm.edges[ei].verts:
                    for ne in v.link_edges:
                        if ne.index in bi and ne.index not in visited:
                            q.append(ne.index)
            vi_set = {bm.edges[ei].verts[k].index for ei in lp for k in range(2)}
            ctr    = sum((_Vec(bm.verts[vi].co[:]) for vi in vi_set), _Vec()) / len(vi_set)
            loop_data.append((len(lp), lp, ctr))

        # Group by edge count, find close pairs.
        from collections import defaultdict as _dd
        by_size: dict = _dd(list)
        for sz, lp, ctr in loop_data:
            by_size[sz].append((lp, ctr))

        n_bridged = 0
        for sz, candidates in by_size.items():
            used: set = set()
            for i, (lp_i, ctr_i) in enumerate(candidates):
                if i in used:
                    continue
                best_j, best_d = None, float("inf")
                for j, (lp_j, ctr_j) in enumerate(candidates):
                    if j <= i or j in used:
                        continue
                    d = (ctr_i - ctr_j).length
                    if d < thresh and d < best_d:
                        best_d, best_j = d, j
                if best_j is None:
                    continue
                lp_j = candidates[best_j][0]
                used.add(i); used.add(best_j)
                try:
                    _bm2.ops.bridge_loops(
                        bm,
                        edges=[bm.edges[ei] for ei in lp_i + lp_j],
                        use_cyclic=True,
                    )
                    n_bridged += 1
                except Exception as exc:
                    _log.warning("bridge_loops failed for pair: %s", exc)

        bm.to_mesh(retopo.data)
        bm.free()
        retopo.data.update()

        # Snap to sculpt surface.
        if n_bridged and props.sculpt_object:
            sw = retopo.modifiers.new("_MelioraBridgeSnap", "SHRINKWRAP")
            sw.target = props.sculpt_object
            sw.wrap_method = "NEAREST_SURFACEPOINT"
            sw.offset = 0.0
            try:
                bpy.ops.object.select_all(action="DESELECT")
                retopo.select_set(True)
                context.view_layer.objects.active = retopo
                bpy.ops.object.modifier_apply(modifier=sw.name)
            except Exception:
                retopo.modifiers.remove(sw)

        level = "INFO" if n_bridged > 0 else "WARNING"
        self.report({level}, f"Bridged {n_bridged} loop pair(s).")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# meliora.draw_guide — modal flow-guide sketching
# ---------------------------------------------------------------------------


class MELIORA_OT_draw_guide(Operator):
    """Sketch flow guide strokes on the sculpt surface.

    Modal operator: LMB-drag draws a stroke projected onto the sculpt,
    Backspace/X removes the last stroke, RMB/Esc/Enter finishes.
    Strokes constrain the orientation field during Remesh (Guided) so the
    output edge loops follow the sketch — the RetopoSketch workflow.
    """

    bl_idname = "meliora.draw_guide"
    bl_label = "Draw Flow Guides"
    bl_options = {"REGISTER", "UNDO"}

    # Minimum mouse travel (pixels) between stroke samples.
    _SAMPLE_PX = 4.0

    @classmethod
    def poll(cls, context):
        props = context.scene.meliora_retopo
        return (
            props.sculpt_object is not None
            and props.sculpt_object.type == "MESH"
            and context.area is not None
            and context.area.type == "VIEW_3D"
        )

    def invoke(self, context, event):
        if context.region_data is None:
            self.report({"ERROR"}, "Draw guides from a 3D viewport.")
            return {"CANCELLED"}
        self._drawing = False
        self._stroke: list = []
        self._last_px = (0.0, 0.0)
        # Capture the invoking area/region: context.area follows the cursor
        # during the modal and may become None or a non-VIEW_3D area, which
        # would break header/redraw calls.
        self._area = context.area
        self._region = context.region
        rt = _get_runtime(context.scene)
        rt["guide_stroke_active"] = None
        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set("PAINT_BRUSH")
        self._area.header_text_set(
            "Flow Guides — LMB drag: draw stroke · Backspace: remove last · RMB/Esc: done"
        )
        self._redraw()
        return {"RUNNING_MODAL"}

    def _redraw(self) -> None:
        if self._area is not None:
            self._area.tag_redraw()

    def _raycast(self, context, event):
        """World-space hit point of the mouse ray on the sculpt, or None."""
        from bpy_extras import view3d_utils  # type: ignore

        region, rv3d = context.region, context.region_data
        coord = (event.mouse_region_x, event.mouse_region_y)
        try:
            origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
            direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)
        except Exception:
            return None

        obj = _props(context).sculpt_object
        depsgraph = context.evaluated_depsgraph_get()
        obj_eval = obj.evaluated_get(depsgraph)
        mw_inv = obj.matrix_world.inverted()
        origin_local = mw_inv @ origin
        dir_local = mw_inv.to_3x3() @ direction
        hit, loc, _normal, _fidx = obj_eval.ray_cast(origin_local, dir_local)
        if not hit:
            return None
        loc_world = obj.matrix_world @ loc
        return (loc_world.x, loc_world.y, loc_world.z)

    def _commit_stroke(self, context) -> None:
        if len(self._stroke) >= 2:
            strokes = list(get_guide_strokes(context.scene))
            strokes.append(self._stroke)
            set_guide_strokes(context.scene, strokes)
        self._stroke = []
        self._drawing = False
        _get_runtime(context.scene)["guide_stroke_active"] = None

    def _finish(self, context):
        self._commit_stroke(context)
        context.window.cursor_modal_restore()
        if self._area is not None:
            self._area.header_text_set(None)
        self._redraw()
        n = len(get_guide_strokes(context.scene))
        self.report({"INFO"}, f"{n} guide stroke(s).")
        return {"FINISHED"}

    def modal(self, context, event):
        # Let viewport navigation through so the artist can orbit mid-session.
        if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"} or (
            event.type == "MOUSEMOVE" and not self._drawing
        ):
            return {"PASS_THROUGH"}

        # Undo/redo chords (Ctrl+Z on Windows/Linux, Cmd+Z on macOS) must
        # reach Blender, not be swallowed as a stroke-removal keystroke.
        if event.ctrl or event.oskey:
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                region = self._region if self._region is not None else context.region
                if region is None or not (
                    0 <= event.mouse_region_x <= region.width
                    and 0 <= event.mouse_region_y <= region.height
                ):
                    return {"PASS_THROUGH"}
                pt = self._raycast(context, event)
                if pt is not None:
                    self._drawing = True
                    self._stroke = [pt]
                    self._last_px = (event.mouse_region_x, event.mouse_region_y)
                    _get_runtime(context.scene)["guide_stroke_active"] = self._stroke
                    self._redraw()
            elif event.value == "RELEASE" and self._drawing:
                self._commit_stroke(context)
                self._redraw()
            return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE" and self._drawing:
            dx = event.mouse_region_x - self._last_px[0]
            dy = event.mouse_region_y - self._last_px[1]
            if dx * dx + dy * dy >= self._SAMPLE_PX * self._SAMPLE_PX:
                pt = self._raycast(context, event)
                self._last_px = (event.mouse_region_x, event.mouse_region_y)
                if pt is not None:
                    self._stroke.append(pt)
                    self._redraw()
            return {"RUNNING_MODAL"}

        # Remove the last committed stroke (bare Backspace/X, no modifiers).
        if event.type in {"BACK_SPACE", "X"} and event.value == "PRESS":
            strokes = list(get_guide_strokes(context.scene))
            if strokes:
                strokes.pop()
                set_guide_strokes(context.scene, strokes)
                self._redraw()
            return {"RUNNING_MODAL"}

        if event.type in {"RIGHTMOUSE", "ESC", "RET"}:
            return self._finish(context)

        return {"RUNNING_MODAL"}


# ---------------------------------------------------------------------------
# meliora.clear_guides
# ---------------------------------------------------------------------------


class MELIORA_OT_clear_guides(Operator):
    """Remove flow guide strokes (all, or just the most recent)."""

    bl_idname = "meliora.clear_guides"
    bl_label = "Clear Guides"
    bl_options = {"REGISTER", "UNDO"}

    only_last: BoolProperty(  # type: ignore[valid-type]
        name="Only Last",
        description="Remove only the most recent stroke.",
        default=False,
    )

    @classmethod
    def poll(cls, context):
        return bool(get_guide_strokes(context.scene))

    def execute(self, context):
        strokes = list(get_guide_strokes(context.scene))
        if self.only_last:
            strokes.pop()
        else:
            strokes = []
        set_guide_strokes(context.scene, strokes)
        for area in context.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
        self.report({"INFO"}, f"{len(strokes)} guide stroke(s) remaining.")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# meliora.guided_remesh — custom field remesh honoring guide strokes
# ---------------------------------------------------------------------------


class MELIORA_OT_guided_remesh(Operator):
    """Remesh with the built-in cross-field solver, following flow guides.

    Unlike QuadriFlow (which accepts no constraints), the built-in field
    remesher pins the orientation field along sketched guide strokes and
    sharp edges, so the resulting edge loops follow the artist's intent.
    Works without strokes too — it then behaves like a plain field remesh.
    """

    bl_idname = "meliora.guided_remesh"
    bl_label = "Remesh (Guided)"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        props = context.scene.meliora_retopo
        return props.sculpt_object is not None and props.sculpt_object.type == "MESH"

    def execute(self, context):
        import bmesh as _bm2
        import collections as _col

        from .. import field_remesh as field_remesh_mod
        from ..compat import apply_modifier

        props = _props(context)
        sculpt = props.sculpt_object
        strokes = get_guide_strokes(context.scene)
        wm = context.window_manager

        try:
            ensure_object_mode()
            wm.progress_begin(0, 100)
            wm.progress_update(5)

            mesh = field_remesh_mod.field_remesh(
                sculpt,
                props.target_faces,
                use_symmetry=props.use_symmetry,
                preserve_sharp=props.use_preserve_sharp,
                n_field_iters=constants.GUIDE_FIELD_ITERATIONS,
                guide_strokes=strokes,
                guide_radius=props.guide_radius,
            )
            wm.progress_update(60)

            # Replace any previous result object.
            old = bpy.data.objects.get("MelioraRetopo_Result")
            if old is not None:
                old_mesh = old.data
                bpy.data.objects.remove(old, do_unlink=True)
                if old_mesh is not None and old_mesh.users == 0:
                    bpy.data.meshes.remove(old_mesh)
            retopo_obj = bpy.data.objects.new("MelioraRetopo_Result", mesh)
            context.collection.objects.link(retopo_obj)

            # --- Post-process: weld period-jump seams ---
            bm = _bm2.new()
            bm.from_mesh(retopo_obj.data)
            bm.edges.ensure_lookup_table()
            bm.verts.ensure_lookup_table()
            interior_edges = [e for e in bm.edges if len(e.link_faces) == 2]
            mean_edge = (
                float(sum(e.calc_length() for e in interior_edges[:500])
                      / max(len(interior_edges[:500]), 1))
                if interior_edges else 0.05
            )
            boundary_verts = [v for v in bm.verts
                              if any(len(e.link_faces) < 2 for e in v.link_edges)]
            if boundary_verts:
                _bm2.ops.remove_doubles(
                    bm, verts=boundary_verts, dist=mean_edge * 0.4
                )
            bm.to_mesh(retopo_obj.data)
            bm.free()
            retopo_obj.data.update()

            wm.progress_update(75)
            n_bridged = _bridge_matching_boundary_loops(retopo_obj, mean_edge)
            if n_bridged:
                _log.info("Bridged %d boundary loop pair(s).", n_bridged)

            # --- Exact loop snap: pull the nearest edge chain onto each stroke ---
            n_snapped = 0
            if strokes and props.snap_to_guides:
                import numpy as _np

                me = retopo_obj.data
                nv, ne = len(me.vertices), len(me.edges)
                if nv and ne:
                    coords = _np.empty(nv * 3, dtype=_np.float64)
                    me.vertices.foreach_get("co", coords)
                    edge_arr = _np.empty(ne * 2, dtype=_np.int32)
                    me.edges.foreach_get("vertices", edge_arr)
                    edge_arr = edge_arr.reshape(-1, 2)

                    snap_radius = mean_edge * constants.GUIDE_SNAP_EDGE_FACTOR
                    v_new, snapped = guides_mod.snap_loops_to_strokes(
                        coords.reshape(-1, 3), edge_arr, strokes, snap_radius
                    )
                    n_snapped = len(snapped)
                    if n_snapped:
                        v_new = guides_mod.relax_around(v_new, edge_arr, snapped)
                        me.vertices.foreach_set("co", v_new.ravel())
                        me.update()

            wm.progress_update(80)

            # --- Snap to the sculpt surface ---
            sw = retopo_obj.modifiers.new("_MelioraGuideSnap", "SHRINKWRAP")
            sw.target = sculpt
            sw.wrap_method = "NEAREST_SURFACEPOINT"
            sw.offset = 0.0
            try:
                apply_modifier(retopo_obj, sw.name)
            except Exception:
                retopo_obj.modifiers.remove(sw)

            wm.progress_update(90)
            if props.subdivisions > 0:
                mod = retopo_obj.modifiers.new("MelioraSubdiv", "SUBSURF")
                mod.levels = props.subdivisions
                mod.render_levels = props.subdivisions
                mod.subdivision_type = "CATMULL_CLARK"
                try:
                    apply_modifier(retopo_obj, mod.name)
                except Exception:
                    retopo_obj.modifiers.remove(mod)

            # --- Metrics ---
            bm_r = _bm2.new()
            bm_r.from_mesh(retopo_obj.data)
            open_edges = sum(1 for e in bm_r.edges if len(e.link_faces) < 2)
            nm_verts = sum(1 for v in bm_r.verts if not v.is_manifold)
            face_types = dict(_col.Counter(len(f.verts) for f in bm_r.faces))
            bm_r.free()

            bpy.ops.object.select_all(action="DESELECT")
            retopo_obj.select_set(True)
            context.view_layer.objects.active = retopo_obj

            n_faces = len(retopo_obj.data.polygons)
            level = "INFO" if open_edges == 0 else "WARNING"
            snap_note = f", {n_snapped} verts snapped to guides" if n_snapped else ""
            self.report(
                {level},
                f"Guided remesh: {n_faces} faces {face_types}, "
                f"{len(strokes)} guides{snap_note}, {open_edges} open edges, {nm_verts} NM verts.",
            )
            wm.progress_update(100)
            return {"FINISHED"}

        except Exception as exc:
            return _report_error(self, exc, "Guided remesh failed")
        finally:
            wm.progress_end()


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


_CLASSES = (
    MELIORA_OT_quadriflow_remesh,
    MELIORA_OT_draw_guide,
    MELIORA_OT_clear_guides,
    MELIORA_OT_guided_remesh,
    MELIORA_OT_inject_semantic_patches,
    MELIORA_OT_bridge_open_loops,
    MELIORA_OT_analyze_mesh,
    MELIORA_OT_build_retopo,
    MELIORA_OT_finalize,
    MELIORA_OT_override_template,
    MELIORA_OT_override_patch,
    MELIORA_OT_rerun_part,
    MELIORA_OT_toggle_mirror,
    MELIORA_OT_validate_library,
)


def register() -> None:
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister() -> None:
    for cls in reversed(_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    _RUNTIME.clear()
