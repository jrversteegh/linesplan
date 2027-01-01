"""Panel with buttons for the available actions and the status of what is selected"""

from collections.abc import Callable
from dataclasses import dataclass

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

SIDES = ("left", "right", "top", "bottom")

STYLE = """
QToolBar { border: none; spacing: 4px; padding: 4px; }
QToolButton { background: white; border: 1px solid #b0b0b0; padding: 4px 8px; }
QToolButton:hover { border-color: #00798c; }
QToolButton:disabled { color: #c0c0c0; border-color: #e0e0e0; }
QLineEdit { background: #f0f0f0; border: 1px solid #e0e0e0; padding: 3px 4px; }
"""
# Space around the buttons
MARGIN = 12
# Widest text that fits in the text box of a status
STATUS_TEXT = "-0000.0000"


@dataclass(frozen=True)
class Action:
    """Something that can be done with what is selected

    Without a button when it isn't available and with a grey one when it isn't enabled.
    `is_enabled` is only used when the action is available."""

    text: str
    description: str  # Tooltip of the button
    run: Callable[[], None]
    is_available: Callable[[], bool]
    is_enabled: Callable[[], bool] = lambda: True


@dataclass(frozen=True)
class Status:
    """Value to show of what is selected. Hidden when the value is None"""

    text: str
    get_value: Callable[[], object]


class StatusBox(QtWidgets.QWidget):
    """Text box that can only be read with a label above or to the left of it"""

    def __init__(self, text):
        super().__init__()
        self.label = QtWidgets.QLabel(text)
        self.box = QtWidgets.QLineEdit(readOnly=True)
        # Keys are for the views
        self.box.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self._layout = QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.Direction.TopToBottom)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self._layout.addWidget(self.label)
        self._layout.addWidget(self.box)
        self.setLayout(self._layout)

    def set_vertical(self, is_vertical):
        """Put the label above the text box or to the left of it

        :returns: Size that it needs
        """
        directions = QtWidgets.QBoxLayout.Direction
        self._layout.setDirection(
            directions.TopToBottom if is_vertical else directions.LeftToRight
        )
        for widget in (self.label, self.box):
            widget.ensurePolished()  # For the size with the style
        label, box = self.label.sizeHint(), self.box.sizeHint()
        # The size hint of a text box is for 17 characters
        metrics = self.box.fontMetrics()
        width = metrics.horizontalAdvance(STATUS_TEXT) + 2 * metrics.averageCharWidth()
        box.setWidth(width)
        self.box.setMinimumWidth(width)
        self.box.setMaximumWidth(16777215 if is_vertical else width)
        spacing = self._layout.spacing()
        if is_vertical:
            height = label.height() + spacing + box.height()
            return QtCore.QSize(max(label.width(), width), height)
        height = max(label.height(), box.height())
        return QtCore.QSize(label.width() + spacing + width, height)


class ActionPanel(QtWidgets.QToolBar):
    """Row or column with buttons at the start and the status at the end

    Has the same thickness with and without these."""

    started = QtCore.Signal()  # Before an action runs

    def __init__(self, actions, statuses=()):
        super().__init__()
        self.setStyleSheet(STYLE)
        self._actions = []
        for action in actions:
            button = QtGui.QAction(action.text, self)
            button.setToolTip(action.description)
            button.triggered.connect(lambda *_, action=action: self._run(action))
            self.addAction(button)
            self._actions.append((action, button))
        space = QtWidgets.QWidget()
        policy = QtWidgets.QSizePolicy.Policy.Expanding
        space.setSizePolicy(policy, policy)
        self.addWidget(space)
        self._statuses = []
        for status in statuses:
            box = StatusBox(status.text)
            self._statuses.append((status, box, self.addWidget(box)))
        self.refresh()

    def _run(self, action):
        self.started.emit()
        # Changes that were finished just now can make the action impossible
        if action.is_available() and action.is_enabled():
            action.run()
        self.refresh()

    def refresh(self):
        """Update the contents after a change of the selection or its state"""
        for action, button in self._actions:
            is_available = action.is_available()
            button.setVisible(is_available)
            button.setEnabled(is_available and action.is_enabled())
        for status, box, item in self._statuses:
            value = status.get_value()
            item.setVisible(value is not None)
            box.box.setText("" if value is None else str(value))

    def set_vertical(self, is_vertical):
        """Change between a column and a row"""
        orientations = QtCore.Qt.Orientation
        self.setOrientation(
            orientations.Vertical if is_vertical else orientations.Horizontal
        )
        self.setMinimumSize(0, 0)
        self.setMaximumSize(16777215, 16777215)  # No maximum
        buttons = [self.widgetForAction(button) for _, button in self._actions]
        for button in buttons:
            button.ensurePolished()  # For the size with the style
            button.setMinimumWidth(0)
        sizes = [button.sizeHint() for button in buttons]
        sizes += [box.set_vertical(is_vertical) for _, box, _ in self._statuses]
        if is_vertical:
            width = max((size.width() for size in sizes), default=0)
            for button in buttons:
                button.setMinimumWidth(width)
            self.setFixedWidth(width + MARGIN)
        else:
            height = max((size.height() for size in sizes), default=0)
            self.setFixedHeight(height + MARGIN)
