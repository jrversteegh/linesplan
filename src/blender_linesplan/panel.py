import logging

import bpy
import bpy_extras

from .model import create_hull, load_model, save_model
from .registry import register_class

_log = logging.getLogger(__name__ + ".panel")


_lines = None


class LinesplanLoad(bpy.types.Operator, bpy_extras.io_utils.ImportHelper):
    bl_idname = "object.linesplan_load"
    bl_label = "Load linesplan"

    filename_ext = ".json"
    filter_glob: bpy.props.StringProperty(
        default="*.json",
        options={"HIDDEN"},
        maxlen=255,
    )

    def execute(self, context):
        global _lines
        _log.info(f"Opening file: {self.filepath}")
        load_model(self.filepath)
        return {"FINISHED"}


class LinesplanSave(bpy.types.Operator, bpy_extras.io_utils.ExportHelper):
    bl_idname = "object.linesplan_save"
    bl_label = "Save linesplan"

    filename_ext = ".json"
    filter_glob: bpy.props.StringProperty(
        default="*.json",
        options={"HIDDEN"},
        maxlen=255,
    )

    def execute(self, context):
        _log.info(f"Saving file: {self.filepath}")
        save_model(self.filepath)
        return {"FINISHED"}


class LinesplanCreateHull(bpy.types.Operator):
    """Create a closed mesh of the hull, that can be exported for 3D printing"""

    bl_idname = "object.linesplan_create_hull"
    bl_label = "Create hull"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            create_hull()
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        return {"FINISHED"}


class LinesplanPanel(bpy.types.Panel):
    bl_label = "Linesplan"
    bl_idname = "OBJECT_PT_linesplan_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Linesplan"

    def draw(self, context):
        layout = self.layout

        layout.operator("object.linesplan_load", text="Load...")
        layout.operator("object.linesplan_save", text="Save...")
        layout.operator("object.linesplan_create_hull", text="Create hull")


register_class(LinesplanLoad)
register_class(LinesplanSave)
register_class(LinesplanCreateHull)
register_class(LinesplanPanel)
