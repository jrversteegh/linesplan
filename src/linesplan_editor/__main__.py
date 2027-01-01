import sys

PACKAGES = ("OpenGL", "PySide6", "appdirs", "pyqtgraph")
INSTRUCTION = """\
The editor needs additional packages: {error}

Install these with:
  pip install "linesplan[editor]"
or, in a clone of the repository, with:
  poetry install --extras editor"""


def _check_packages():
    """Exit with an instruction when the optional packages aren't installed"""
    try:
        for name in PACKAGES:
            __import__(name)
    except ModuleNotFoundError as e:
        if e.name not in PACKAGES:
            raise
        sys.exit(INSTRUCTION.format(error=e))


def main():
    _check_packages()
    import pyqtgraph as pg

    from .window import Window

    app = pg.mkQApp("Linesplan editor")
    window = Window()
    window.show()
    if len(sys.argv) > 1:
        window.open_file(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
