import copy
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")
import bmesh

from blender_linesplan import model, panel
from linesplan import Frame, Lines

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


    def test_gap(self):
        # There is nothing between two points on the center line
        lines = Lines()
        points = [[0, 1], [1, 2], [0, 3], [0, 4], [1, 5], [0, 5]]
        lines.add_frame(Frame(points, x=2))
        lines.frames[0].chines = [2, 3, 4]
        filename = scriptdir / "../output/gap.json"
        lines.save(filename)
        for curve in bpy.data.curves:
            bpy.data.curves.remove(curve)
        loaded = model.Model(filename)
        self.assertEqual(points, loaded.lines.frames[0].yz)
        (curve,) = bpy.data.curves
        self.assertEqual(
            [points[0:3], points[3:5], points[4:6]],
            [[list(p.co[1:3]) for p in spline.points] for spline in curve.splines],
        )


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


class TestStl(unittest.TestCase):
    """Creates .stl files for 3D printing in the test output directory"""

    scale = 1 / 50

    def create_stl(self, name):
        filename = scriptdir / f"../output/{name}.stl"
        filename.unlink(missing_ok=True)
        model.load_model(scriptdir / f"../data/{name}.json")
        hull = model.create_hull()
        bpy.context.view_layer.update()
        for obj in bpy.context.scene.objects:
            obj.select_set(obj == hull)
        # Model is in m, .stl files for printing are in mm
        bpy.ops.wm.stl_export(
            filepath=str(filename),
            export_selected_objects=True,
            global_scale=1000 * self.scale,
        )
        # Binary .stl: 80 bytes header, triangle count and for each triangle a normal,
        # three vertices and two bytes of attributes
        data = np.fromfile(filename, dtype=np.uint8)
        count = int(data[80:84].view("<u4")[0])
        triangles = data[84:].reshape(count, 50)[:, 12:48].copy().view("<f4")
        return triangles.reshape(count, 3, 3).astype(float)

    def check_stl(self, name, size):
        triangles = self.create_stl(name)
        points = triangles.reshape(-1, 3)
        np.testing.assert_allclose(np.ptp(points, axis=0), size, atol=0.1)
        # In a closed mesh, every edge is used once in either direction
        corners = [[tuple(point) for point in triangle] for triangle in triangles]
        edges = [(t[i], t[i - 2]) for t in corners for i in range(3)]
        self.assertEqual(len(edges), len(set(edges)))
        self.assertEqual(set(edges), {(b, a) for a, b in edges})
        a, b, c = triangles.transpose(1, 0, 2)
        self.assertGreater(np.sum(a * np.cross(b, c)), 0)  # Faces point outwards

    def test_tally_ho(self):
        self.check_stl("tally_ho", [287.8, 78.6, 79.4])

    def test_grendel(self):
        self.check_stl("grendel_sailer", [178.0, 51.0, 28.6])
