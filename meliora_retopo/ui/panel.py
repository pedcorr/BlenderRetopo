"""N-Panel UI under View3D > Meliora Retopo."""

from __future__ import annotations

import bpy  # type: ignore
from bpy.types import Panel  # type: ignore

from ..logging_setup import get_logger
from .operators import _RUNTIME

_log = get_logger("ui.panel")


def _runtime(context):
    return _RUNTIME.get(context.scene.name) or {}


def _has_vgs(context) -> bool:
    props = context.scene.meliora_retopo
    obj = props.sculpt_object
    return bool(obj and obj.vertex_groups)


def _effective_mode(context) -> str:
    props = context.scene.meliora_retopo
    if props.retopo_mode == "AUTO":
        return "TEMPLATE" if _has_vgs(context) else "QUADRIFLOW"
    return props.retopo_mode


def _stage(context) -> str:
    rt = _runtime(context)
    mode = _effective_mode(context)
    if mode == "QUADRIFLOW":
        return "READY TO REMESH" if context.scene.meliora_retopo.sculpt_object else "PICK A SCULPT"
    if rt.get("placed_objects"):
        return "READY TO FINALIZE"
    if rt.get("manifest"):
        return "READY TO BUILD"
    if context.scene.meliora_retopo.sculpt_object:
        return "READY TO ANALYZE"
    return "PICK A SCULPT"


class MELIORA_PT_main(Panel):
    bl_label = "Meliora Retopo"
    bl_idname = "MELIORA_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Meliora Retopo"

    def draw_header(self, context):
        self.layout.label(text="", icon="MESH_DATA")

    def draw(self, context):
        layout = self.layout
        props = context.scene.meliora_retopo
        mode = _effective_mode(context)

        # Stage badge
        badge = layout.box()
        row = badge.row()
        row.alignment = "CENTER"
        row.label(text=_stage(context), icon="DOT")

        layout.separator(factor=0.5)

        # Sculpt picker
        col = layout.column(align=True)
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(props, "sculpt_object", icon="OUTLINER_OB_MESH")

        layout.separator(factor=0.5)

        # Mode selector (row of icons)
        row = layout.row(align=True)
        row.prop_enum(props, "retopo_mode", "QUADRIFLOW")
        row.prop_enum(props, "retopo_mode", "TEMPLATE")
        row.prop_enum(props, "retopo_mode", "AUTO")

        # Auto-mode hint
        if props.retopo_mode == "AUTO":
            hint = layout.row()
            hint.alignment = "CENTER"
            hint.scale_y = 0.75
            if _has_vgs(context):
                hint.label(text="Auto → Template mode (VGs detected)", icon="INFO")
            else:
                hint.label(text="Auto → QuadriFlow (no VGs)", icon="INFO")

        layout.separator(factor=0.5)

        # ---- QuadriFlow controls ------------------------------------------
        if mode == "QUADRIFLOW":
            col = layout.column(align=True)
            col.use_property_split = True
            col.use_property_decorate = False
            col.prop(props, "target_faces")
            col.prop(props, "subdivisions")
            row2 = col.row(align=True)
            row2.prop(props, "use_symmetry",     toggle=True)
            row2.prop(props, "use_preserve_sharp", toggle=True)

            # ---- Flow guides (RetopoSketch-style edge-flow control) --------
            from .operators import get_guide_strokes
            strokes = get_guide_strokes(context.scene)

            layout.separator(factor=0.3)
            gbox = layout.box()
            ghead = gbox.row(align=True)
            ghead.label(
                text=f"Flow Guides ({len(strokes)})" if strokes else "Flow Guides",
                icon="GREASEPENCIL",
            )
            ghead.prop(props, "show_guides", text="", icon="HIDE_OFF" if props.show_guides else "HIDE_ON")
            grow = gbox.row(align=True)
            grow.operator("meliora.draw_guide", text="Draw", icon="GREASEPENCIL")
            if strokes:
                op_last = grow.operator("meliora.clear_guides", text="", icon="LOOP_BACK")
                op_last.only_last = True
                op_all = grow.operator("meliora.clear_guides", text="", icon="X")
                op_all.only_last = False
            gcol = gbox.column(align=True)
            gcol.use_property_split = True
            gcol.use_property_decorate = False
            gcol.prop(props, "guide_radius")
            gcol.prop(props, "snap_to_guides")

            layout.separator(factor=0.5)
            big = layout.row()
            big.scale_y = 2.0
            if strokes:
                big.operator("meliora.guided_remesh", text="Remesh (Guided)", icon="MOD_REMESH")
                alt = layout.row()
                alt.operator(
                    "meliora.quadriflow_remesh",
                    text="Remesh (QuadriFlow — ignores guides)",
                    icon="MOD_REMESH",
                )
            else:
                big.operator("meliora.quadriflow_remesh", text="Remesh", icon="MOD_REMESH")

            # Show patch-injection controls + status once a result mesh exists
            retopo = bpy.data.objects.get("MelioraRetopo_Result")
            if retopo:
                layout.separator(factor=0.3)
                row_inj = layout.row(align=True)
                row_inj.prop(props, "inject_concavities", text="Eye/Mouth", toggle=True)
                op = row_inj.operator(
                    "meliora.inject_semantic_patches",
                    text="Inject Patches",
                    icon="MESH_GRID",
                )
                op.inject_concavities = props.inject_concavities

                # Live mesh stats
                try:
                    import bmesh as _bm_panel
                    bm_p = _bm_panel.new()
                    bm_p.from_mesh(retopo.data)
                    bm_p.edges.ensure_lookup_table()
                    bm_p.verts.ensure_lookup_table()
                    n_faces    = len(bm_p.faces)
                    open_e     = sum(1 for e in bm_p.edges if len(e.link_faces) < 2)
                    nm_v       = sum(1 for v in bm_p.verts if not v.is_manifold)
                    # Count boundary loops
                    bi_p = {e.index for e in bm_p.edges if len(e.link_faces) < 2}
                    vis_p: set = set(); n_loops = 0
                    for s in bi_p:
                        if s not in vis_p:
                            n_loops += 1; q_p = [s]
                            while q_p:
                                ei = q_p.pop()
                                if ei in vis_p: continue
                                vis_p.add(ei)
                                for vp in bm_p.edges[ei].verts:
                                    for ne in vp.link_edges:
                                        if ne.index in bi_p and ne.index not in vis_p:
                                            q_p.append(ne.index)
                    bm_p.free()

                    stat_box = layout.box()
                    stat_row = stat_box.row()
                    stat_row.scale_y = 0.8
                    stat_row.label(
                        text=f"{n_faces} quads  ·  {n_loops} open rings",
                        icon="CHECKMARK" if nm_v == 0 else "ERROR",
                    )
                    if nm_v:
                        stat_box.label(text=f"⚠ {nm_v} non-manifold verts", icon="ERROR")

                    # Bridge Pairs button — only show when open loops exist
                    if n_loops > 0:
                        layout.separator(factor=0.2)
                        col_br = layout.column(align=True)
                        col_br.use_property_split = True
                        col_br.use_property_decorate = False
                        col_br.prop(props, "bridge_threshold")
                        col_br.operator(
                            "meliora.bridge_open_loops",
                            text=f"Bridge Pairs ({n_loops} rings)",
                            icon="MOD_EDGESPLIT",
                        )
                except Exception:
                    pass

        # ---- Template controls --------------------------------------------
        else:
            col = layout.column(align=True)
            col.use_property_split = True
            col.use_property_decorate = False
            col.prop(props, "library_path")
            col.prop(props, "use_field_orientation")
            sub = col.column(align=True)
            sub.active = props.use_field_orientation
            sub.prop(props, "field_weight", slider=True)

            layout.separator(factor=0.5)

            rt = _runtime(context)
            big = layout.row()
            big.scale_y = 1.6
            if not rt.get("manifest"):
                big.operator("meliora.analyze_mesh", icon="VIEWZOOM")
            elif not rt.get("placed_objects"):
                big.operator("meliora.build_retopo", icon="MOD_BUILD")
            else:
                big.operator("meliora.finalize", icon="CHECKMARK")


class MELIORA_PT_manifest(Panel):
    bl_label = "Part Manifest"
    bl_idname = "MELIORA_PT_manifest"
    bl_parent_id = "MELIORA_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Meliora Retopo"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _effective_mode(context) == "TEMPLATE"

    def draw_header(self, context):
        mf = _runtime(context).get("manifest") or {}
        self.layout.label(text=f"({len(mf)})" if mf else "")

    def draw(self, context):
        layout = self.layout
        mf = _runtime(context).get("manifest")
        if not mf:
            layout.label(text="Run Analyze Mesh first.", icon="INFO")
            return

        for part_name, entry in mf.items():
            box = layout.box()
            row = box.row(align=True)
            row.label(text=part_name, icon=_status_icon(entry))
            template_label = (
                entry.template_id.rsplit("/", 1)[-1]
                if entry.template_id
                else "UNRESOLVED"
            )
            right = row.row()
            right.alignment = "RIGHT"
            right.label(text=template_label)

            info = box.column(align=True)
            info.scale_y = 0.85
            info.label(text=f"match: {entry.match_type}   pose: {entry.pose_confidence}")
            if entry.stats.hard_surface:
                info.label(text="hard surface — field constraints active", icon="MOD_BEVEL")
            if entry.flagged and entry.flag_reason:
                info.label(text=entry.flag_reason, icon="ERROR")

            actions = box.row(align=True)
            actions.scale_y = 0.95
            op = actions.operator("meliora.rerun_part", text="Re-run", icon="FILE_REFRESH")
            op.part_name = part_name
            if entry.mirror_candidate:
                op2 = actions.operator(
                    "meliora.toggle_mirror",
                    text="Mirror" if not entry.use_mirror else "Mirror ✓",
                    icon="MOD_MIRROR",
                    depress=entry.use_mirror,
                )
                op2.part_name = part_name


def _status_icon(entry) -> str:
    if not entry.template_id:
        return "CANCEL"
    if entry.confidence == "high" and entry.pose_confidence == "high":
        return "CHECKMARK"
    if entry.stats.hard_surface:
        return "MOD_BEVEL"
    if entry.flagged:
        return "ERROR"
    return "QUESTION"


class MELIORA_PT_seams(Panel):
    bl_label = "Seam Status"
    bl_idname = "MELIORA_PT_seams"
    bl_parent_id = "MELIORA_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Meliora Retopo"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return _effective_mode(context) == "TEMPLATE"

    def draw_header(self, context):
        graph = _runtime(context).get("seam_graph")
        if graph:
            self.layout.label(text=f"({len(graph.seams)})")

    def draw(self, context):
        layout = self.layout
        graph = _runtime(context).get("seam_graph")
        if not graph:
            layout.label(text="Run Build Retopo first.", icon="INFO")
            return
        for s in graph.seams:
            row = layout.row(align=True)
            state = s.state.value
            if state == "unresolvable":
                row.label(text=s.seam_id, icon="X")
            elif state == "filled":
                row.label(text=s.seam_id, icon="CHECKMARK")
            elif state == "merged":
                row.label(text=s.seam_id, icon="LINKED")
            else:
                row.label(text=s.seam_id, icon="QUESTION")
            counts = (
                f"{s.edge_count_a}→"
                f"{s.edge_count_b if s.edge_count_b is not None else 'cap'}"
            )
            sub = row.row()
            sub.alignment = "RIGHT"
            sub.label(text=counts)


class MELIORA_PT_options(Panel):
    bl_label = "Options"
    bl_idname = "MELIORA_PT_options"
    bl_parent_id = "MELIORA_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Meliora Retopo"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.meliora_retopo
        mode = _effective_mode(context)
        col = layout.column(align=True)
        col.use_property_split = True
        col.use_property_decorate = False
        col.prop(props, "merge_distance")
        if mode == "QUADRIFLOW":
            col.prop(props, "bridge_threshold")
        if mode == "TEMPLATE":
            col.prop(props, "show_overlays")
            col.separator(factor=0.5)
            col.prop(props, "raycast_positions")
            col.prop(props, "medial_slices")
            col.prop(props, "confidence_threshold")
            col.separator(factor=0.5)
            col.prop(props, "shrinkwrap_offset")
        layout.separator(factor=0.5)
        layout.operator("meliora.validate_library", icon="LIBRARY_DATA_BROKEN")


class MELIORA_PT_about(Panel):
    bl_label = "About"
    bl_idname = "MELIORA_PT_about"
    bl_parent_id = "MELIORA_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Meliora Retopo"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.scale_y = 0.85
        col.label(text="Meliora Retopo v2.0", icon="INFO")
        col.label(text="Hybrid semantic + field retopology")
        col.separator(factor=0.5)
        col.label(text="QuadriFlow mode:", icon="MOD_REMESH")
        col.label(text=" Remesh → all-quad, any mesh")
        col.label(text=" Draw → sketch flow guides;")
        col.label(text="   Remesh (Guided) follows them")
        col.label(text=" Inject Patches → joints, eye,")
        col.label(text="   mouth, limb caps auto-detected")
        col.label(text=" Bridge Pairs → close outlet rings")
        col.separator(factor=0.5)
        col.label(text="Template mode:", icon="MESH_GRID")
        col.label(text=" Requires named vertex groups")
        col.label(text=" Anatomical edge flow")
        col.separator(factor=0.5)
        col.label(text="Outlet rings = inner socket", icon="QUESTION")
        col.label(text=" openings (eye, mouth) — left open")
        col.label(text=" for eyeball/teeth insertion.")


_CLASSES = (
    MELIORA_PT_main,
    MELIORA_PT_manifest,
    MELIORA_PT_seams,
    MELIORA_PT_options,
    MELIORA_PT_about,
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
