import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
for name in ("PySide6", "pyqtgraph", "OpenGL", "appdirs"):
    pytest.importorskip(name)

import pyqtgraph as pg
from pyqtgraph.Qt import QtTest, QtWidgets

from linesplan_editor import preferences
from linesplan_editor.window import Window

scriptdir = Path(__file__).parent


class HullView(QtWidgets.QWidget):
    """Replaces the 3D view, which needs OpenGL"""

    def set_frames(self, *_):
        pass

    def select(self, *_):
        pass


class TestPreferences(unittest.TestCase):

    def setUp(self):
        self.app = pg.mkQApp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "linesplan" / "editor.json"
        for patch in (
            mock.patch.object(
                preferences, "user_config_dir", return_value=str(self.path.parent)
            ),
            mock.patch("linesplan_editor.window.HullView", HullView),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def open_window(self):
        window = Window()
        window.show()
        window.open_file(scriptdir / "../data/grendel_sailer.json")
        window.select(0)
        QtTest.QTest.qWait(50)
        return window

    @staticmethod
    def get_sizes(window):
        return (
            [window.width(), window.height()],
            preferences.get_relative(window._splitter.sizes()),
            preferences.get_relative(window._plan_views.get_heights()),
        )

    def check_sizes(self, window, expected):
        size, widths, heights = self.get_sizes(window)
        self.assertEqual(expected[0], size)
        self.assertAlmostEqual(expected[1][0], widths[0], delta=0.01)
        self.assertAlmostEqual(expected[2][0], heights[0], delta=0.01)

    def test_sizes(self):
        window = self.open_window()
        size = [window.width(), window.height()]
        self.check_sizes(window, (size, [0.5, 0.5], [0.667, 0.333]))
        window.resize(700, 650)
        QtTest.QTest.qWait(50)
        window._splitter.setSizes([400, 300])
        window._plan_views.set_heights([1, 1])
        expected = self.get_sizes(window)
        # Also when the curvature view is hidden at the end
        window.select(None)
        window.close()
        self.assertTrue(self.path.exists())
        for _ in range(2):
            window = self.open_window()
            self.check_sizes(window, expected)
            window.close()

    def test_maximized(self):
        window = self.open_window()
        window.resize(700, 600)
        window.showMaximized()
        QtTest.QTest.qWait(50)
        window._splitter.setSizes([500, 300])
        expected = self.get_sizes(window)
        window.close()
        window = self.open_window()
        self.assertTrue(window.isMaximized())
        self.check_sizes(window, expected)
        window.showNormal()
        QtTest.QTest.qWait(50)
        self.assertEqual([700, 600], [window.width(), window.height()])
        window.close()

    def test_invalid(self):
        self.path.parent.mkdir()
        sizes = {"window_size": [700, 600], "view_widths": [1, 0]}
        for text, expected in (
            ("", {}),
            ("[1, 2]", {}),
            (json.dumps({"window_size": ["a", 1], "is_maximized": 3}), {}),
            (json.dumps(sizes), {"window_size": [700, 600]}),
        ):
            with self.subTest(text=text):
                self.path.write_text(text)
                self.assertEqual(
                    {**preferences.DEFAULTS, **expected}, preferences.load_preferences()
                )

    def test_not_writable(self):
        self.path.parent.write_text("File instead of a directory")
        self.open_window().close()


if __name__ == "__main__":
    unittest.main()
