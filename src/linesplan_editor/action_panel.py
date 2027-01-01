"""Panel with buttons for the actions that are available for what is selected"""

from collections.abc import Callable
from dataclasses import dataclass

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

SIDES = ("left", "right", "top", "bottom")

STYLE = """
QToolBar { border: none; spacing: 4px; padding: 4px; }
QToolButton { background: white; border: 1px solid #b0b0b0; padding: 4px 8px; }
QToolButton:hover { border-color: #00798c; }
QToolButton:disabled { color: #c0c0c0; border-color: #e0e0e0; }
"""
# Space around the buttons
MARGIN = 12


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


class ActionPanel(QtWidgets.QToolBar):
    """Row or column of buttons. Has the same thickness with and without buttons"""

    started = QtCore.Signal()  # Before an action runs

    def __init__(self, actions):
        super().__init__()
        self.setStyleSheet(STYLE)
        self._actions = []
        for action in actions:
            button = QtGui.QAction(action.text, self)
            button.setToolTip(action.description)
            button.triggered.connect(lambda *_, action=action: self._run(action))
            self.addAction(button)
            self._actions.append((action, button))
        self.refresh()

    def _run(self, action):
        self.started.emit()
        action.run()
        self.refresh()

    def refresh(self):
        """Update the buttons after a change of the selection or its state"""
        for action, button in self._actions:
            is_available = action.is_available()
            button.setVisible(is_available)
            button.setEnabled(is_available and action.is_enabled())

    def set_vertical(self, is_vertical):
        """Change between a column and a row of buttons"""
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
        if is_vertical:
            width = max((size.width() for size in sizes), default=0)
            for button in buttons:
                button.setMinimumWidth(width)
            self.setFixedWidth(width + MARGIN)
        else:
            height = max((size.height() for size in sizes), default=0)
            self.setFixedHeight(height + MARGIN)
