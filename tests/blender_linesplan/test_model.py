import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import pytest

bpy = pytest.importorskip("bpy")
import bmesh

from blender_linesplan import model, panel

scriptdir = Path(os.path.dirname(os.path.realpath(__file__)))


class TestModel(unittest.TestCase):

    def test_import_without_linesplan(self):
        script = "import sys; sys.modules['linesplan'] = None; import blender_linesplan"
        env = {**os.environ, "PYTHONPATH": str(Path(model.__file__).parents[1])}
        subprocess.run([sys.executable, "-c", script], env=env, check=True)

    def test_save_last_loaded(self):
        model.models.clear()
        filename = scriptdir / "../output/blender.json"
        for name in ("tally_ho", "grendel_sailer"):
            model.load_model(scriptdir / f"../data/{name}.json")
        model.save_model(filename)
        with open(filename) as f:
            self.assertEqual(21, len(json.load(f)["frames"]))


class TestCreateHull(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        bpy.utils.register_class(panel.LinesplanCreateHull)

    @classmethod
    def tearDownClass(cls):
        bpy.utils.unregister_class(panel.LinesplanCreateHull)

    def setUp(self):
        model.models.clear()

    def test_create_hull(self):
        model.load_model(scriptdir / "../data/tally_ho.json")
        original = copy.deepcopy(model.models[0].lines)
        self.assertEqual({"FINISHED"}, bpy.ops.object.linesplan_create_hull())
        mesh = bpy.context.scene.objects["Hull"].data
        self.assertFalse(mesh.validate())  # True when it had to be corrected
        bm = bmesh.new()
        bm.from_mesh(mesh)
        self.assertTrue(all(edge.is_manifold for edge in bm.edges))
        self.assertTrue(all(edge.is_contiguous for edge in bm.edges))
        self.assertGreater(bm.calc_volume(signed=True), 0)
        bm.free()
        # Fitted splines shouldn't end up in the loaded lines
        for f1, f2 in zip(original.frames, model.models[0].lines.frames):
            self.assertEqual([], f2.splines)
            self.assertEqual(f1.yz, f2.yz)

    def test_nothing_loaded(self):
        with self.assertRaisesRegex(RuntimeError, "No linesplan loaded"):
            bpy.ops.object.linesplan_create_hull()
