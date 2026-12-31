import sys

import pyqtgraph as pg

from .window import Window


def main():
    app = pg.mkQApp("Linesplan editor")
    window = Window()
    window.show()
    if len(sys.argv) > 1:
        window.open_file(sys.argv[1])
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
