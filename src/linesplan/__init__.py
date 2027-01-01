import importlib.metadata

metadata = importlib.metadata.metadata("linesplan")

__version__ = metadata["Version"]
__author__ = metadata["Author"]

from .lines import (
    BSpline,
    DeckLine,
    Frame,
    FrameTop,
    Gunwale,
    Line,
    Lines,
    Vertical,
    Waterline,
    load_lines_plan,
    save_lines_plan,
)
from .skin import Skin
