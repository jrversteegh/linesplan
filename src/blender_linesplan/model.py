import copy

import bpy

# Import linesplan only where it's used. It may not be installed yet and the add-on has
# to load without it, because its preferences are used to install it.

models = []


class Model:
    lines = None
    frames = None

    def __init__(self, filename):
        from linesplan import load_lines_plan

        self.lines = load_lines_plan(filename)
        self.setup_frames()

    def save(self, filename):
        from linesplan import save_lines_plan

        save_lines_plan(self.lines, filename)

    def setup_frames(self):
        scene = bpy.context.scene
        for i, frame in enumerate(self.lines.frames):
            curve = bpy.data.curves.new(name=f"Frame_{i}", type="CURVE")
            j = 0
            x = frame.x

            def add_spline(c):
                points = [(y, z) for (y, z) in frame.yz[j : c + 1]]
                spline = curve.splines.new(type="POLY")
                spline.points.add(len(points) - 1)
                for k, (y, z) in enumerate(points):
                    spline.points[k].co = x, y, z, 1
                return c

            for c in frame.chines:
                j = add_spline(c)
            add_spline(len(frame))
            curve_obj = bpy.data.objects.new(f"{curve.name}_Object", curve)
            scene.collection.objects.link(curve_obj)

    def create_hull(self):
        """Create closed mesh of the hull, e.g. for 3D printing"""
        try:
            from linesplan import Skin
        except ImportError:
            raise ValueError("Installed linesplan is too old. Please update")

        frames = self.lines.frames
        if not all(frame.splines for frame in frames):
            # Fit a copy, because the fitted points shouldn't end up in a saved file
            lines = copy.deepcopy(self.lines)
            lines.fit_splines()
            frames = lines.frames
        vertices, faces = Skin(frames).get_mesh()
        mesh = bpy.data.meshes.new(name="Hull")
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        hull = bpy.data.objects.new("Hull", mesh)
        bpy.context.scene.collection.objects.link(hull)
        return hull


def load_model(filename):
    models.append(Model(filename))


def save_model(filename):
    if models:
        models[-1].save(filename)


def create_hull():
    if not models:
        raise ValueError("No linesplan loaded")
    return models[-1].create_hull()
