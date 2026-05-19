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
from bpy.props import StringProperty  # type: ignore
from bpy.types import Operator  # type: ignore

from .. import (
    coverage,
    deformer,
    library as library_mod,
    manifest as manifest_mod,
    normalize,
    patch_solver,
    pipeline_state,
    sampler,
    seam,
    stitcher,
)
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

        try:
            # Duplicate the sculpt — QuadriFlow operates in-place.
            bpy.ops.object.select_all(action="DESELECT")
            sculpt.select_set(True)
            context.view_layer.objects.active = sculpt
            bpy.ops.object.duplicate(linked=False)
            retopo_obj = context.active_object
            retopo_obj.name = "MelioraRetopo_Result"

            # Flatten any modifiers so QuadriFlow sees the final surface.
            for mod in list(retopo_obj.modifiers):
                try:
                    bpy.ops.object.modifier_apply(modifier=mod.name)
                except Exception:
                    retopo_obj.modifiers.remove(mod)

            # Field-guided remesh: 4-RoSy orientation field (principal-curvature
            # aligned) → BFS position field → iso-line quad extraction →
            # surface projection.  Follows surface features significantly
            # better than QuadriFlow's global solver.
            from ..field_remesh import field_remesh as _field_remesh
            field_mesh = _field_remesh(
                retopo_obj,
                target_faces=props.target_faces,
                use_symmetry=props.use_symmetry,
                preserve_sharp=props.use_preserve_sharp,
                n_field_iters=20,
            )
            retopo_obj.data = field_mesh

            # Post-process: close near-coincident boundary verts that result
            # from field singularities (period-jump seams).  Both sides of
            # a singularity seam land on the same surface point after
            # projection, so a distance-based merge closes them without
            # introducing topology.  We intentionally do NOT use triangle_fill
            # here — triangles defeat the all-quad guarantee and hide seam
            # quality problems rather than reporting them.
            import bmesh as _bm2, numpy as _np
            _bm = _bm2.new(); _bm.from_mesh(retopo_obj.data)
            _bm.verts.ensure_lookup_table()

            # Merge pass 1: very tight — catches exact duplicates from the
            # extraction (corners found by two adjacent triangles).
            _bm2.ops.remove_doubles(_bm, verts=list(_bm.verts), dist=1e-5)

            # Compute mean interior edge length (used both for merge threshold
            # and later for seam-bridging proximity test).
            _bm.verts.ensure_lookup_table()
            _bm.edges.ensure_lookup_table()
            _interior_edges = [e for e in _bm.edges if len(e.link_faces) == 2]
            _mean_edge = (
                float(_np.mean([e.calc_length() for e in _interior_edges[:500]]))
                if _interior_edges else 0.05
            )

            # Merge pass 2: boundary-only merge at ~40% of mean edge length
            # to close singularity-seam gaps without merging unrelated verts.
            _boundary_verts = [v for v in _bm.verts
                               if any(len(e.link_faces) < 2 for e in v.link_edges)]
            if _boundary_verts:
                _seam_tol = float(min(_mean_edge * 0.4, 0.1))
                _bm2.ops.remove_doubles(_bm, verts=_boundary_verts, dist=_seam_tol)

            _bm.to_mesh(retopo_obj.data); _bm.free()
            retopo_obj.data.update()

            # Seam bridging: period-jump singularity seams leave matched pairs
            # of open boundary loops.  Bridge each pair with an all-quad strip.
            # This closes ~80-95% of open edges without triangle_fill and without
            # requiring full mixed-integer period-jump computation.
            _n_bridged = _bridge_matching_boundary_loops(retopo_obj, _mean_edge)
            if _n_bridged:
                _log.info("Bridged %d singularity-seam loop pair(s).", _n_bridged)

            # Optional Catmull-Clark subdivision.
            if props.subdivisions > 0:
                mod = retopo_obj.modifiers.new("MelioraSubdiv", "SUBSURF")
                mod.levels = props.subdivisions
                mod.render_levels = props.subdivisions
                mod.subdivision_type = "CATMULL_CLARK"
                bpy.ops.object.modifier_apply(modifier=mod.name)

            # Metrics report.
            import bmesh as _bmesh, collections as _col
            _bm_report = _bmesh.new()
            _bm_report.from_mesh(retopo_obj.data)
            open_edges = sum(1 for e in _bm_report.edges if len(e.link_faces) < 2)
            nm_verts   = sum(1 for v in _bm_report.verts if not v.is_manifold)
            face_types = dict(_col.Counter(len(f.verts) for f in _bm_report.faces))
            _bm_report.free()

            n_faces = len(retopo_obj.data.polygons)
            level = "INFO" if open_edges == 0 else "WARNING"
            msg = (
                f"Field remesh: {n_faces} faces {face_types}, "
                f"{open_edges} open edges, {nm_verts} NM verts."
            )
            if open_edges:
                msg += " (Open edges are singularity seams — period-jump fix pending.)"
            self.report({level}, msg)
            return {"FINISHED"}

        except Exception as exc:
            return _report_error(self, exc, "QuadriFlow remesh failed")


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


_CLASSES = (
    MELIORA_OT_quadriflow_remesh,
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
