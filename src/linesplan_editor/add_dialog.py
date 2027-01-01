"""Dialog with the properties of a new frame, waterline or vertical"""

from pyqtgraph.Qt import QtWidgets

DEFAULT_COUNT = 10

# Title, label of the offset and its minimum, by axis to look along. At y=0 is the center
# line, which isn't one of the verticals
TEXTS = {
    "X": ("Add frame", "Position (x)", -1e6),
    "Y": ("Add vertical", "Distance from center line (y)", 1e-3),
    "Z": ("Add waterline", "Height (z)", -1e6),
}


class AddDialog(QtWidgets.QDialog):

    def __init__(self, parent, axis, minimum_count=2):
        """Create dialog

        :param axis: Axis perpendicular to the plane of the new object
        :param minimum_count: Minimum number of points
        """
        super().__init__(parent)
        title, label, minimum = TEXTS[axis]
        self.setWindowTitle(title)
        self.offset_box = QtWidgets.QDoubleSpinBox()
        self.offset_box.setDecimals(3)
        self.offset_box.setSingleStep(0.1)
        self.offset_box.setRange(minimum, 1e6)
        self.offset_box.setValue(0.0)
        self.count_box = QtWidgets.QSpinBox()
        self.count_box.setRange(minimum_count, 1000)
        self.count_box.setValue(DEFAULT_COUNT)
        names = QtWidgets.QDialogButtonBox.StandardButton
        buttons = QtWidgets.QDialogButtonBox(names.Ok | names.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout = QtWidgets.QFormLayout(self)
        layout.addRow(label, self.offset_box)
        layout.addRow("Number of points", self.count_box)
        layout.addRow(buttons)
        self.offset_box.selectAll()

    @property
    def offset(self):
        return self.offset_box.value()

    @property
    def count(self):
        return self.count_box.value()
