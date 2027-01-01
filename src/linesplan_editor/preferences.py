"""Preferences of the editor that are kept between sessions"""

import json
import sys
from pathlib import Path

from appdirs import user_config_dir

from .action_panel import SIDES

FILENAME = "editor.json"

DEFAULTS = {
    "window_size": [1400, 800],
    "is_maximized": False,
    "is_3d_view_visible": True,
    "is_hydrostatics_visible": False,
    "is_curvature_visible": True,
    # Relative widths of the views on the left and on the right
    "view_widths": [0.5, 0.5],
    # Relative heights of the 2D view and the curvature view
    "plan_view_heights": [0.667, 0.333],
    # Relative heights of the 3D view and the hydrostatics
    "right_view_heights": [0.667, 0.333],
    "action_panel_side": "right",
}


def _get_path():
    return Path(user_config_dir("linesplan", appauthor=False)) / FILENAME


def _is_valid(value, default):
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, str):
        return value in SIDES
    return (
        isinstance(value, list)
        and len(value) == len(default)
        and all(type(v) in (int, float) and 0 < v < 1e5 for v in value)
    )


def load_preferences():
    """Load preferences. Uses the defaults for those that are missing or invalid"""
    try:
        with open(_get_path(), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict):
        data = {}
    return {
        name: data[name] if _is_valid(data.get(name), default) else default
        for name, default in DEFAULTS.items()
    }


def save_preferences(preferences):
    """Save preferences"""
    path = _get_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(preferences, f, indent=2)
    except OSError as e:
        print(f"Can't save preferences: {e}", file=sys.stderr)


def get_relative(sizes):
    """Get relative sizes, with a sum of 1"""
    return [round(size / sum(sizes), 3) for size in sizes]
