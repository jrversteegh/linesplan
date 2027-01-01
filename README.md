Linesplan
=========

Python module for managing ship lines plans and evaluating hydrostatics and stability.
This package contains these modules:
 - The `linesplan` python module
 - A blender pluging called `blender_linesplan`
 - An interactive editor for frames called `linesplan_editor`

The `linesplan` module can be installed directly from pypi, the `blender_linesplan` 
plugin can be downloaded from [gumroad](https://jrversteegh.gumroad.com/l/blender_linesplan)

The editor needs some additional packages:

```
pip install linesplan[editor]
linesplan-editor tests/data/tally_ho.json
```

Click a frame in the 2D view to select it. To change it, click one of its control points
and drag that or move it with the arrow keys. Another click on the point or the frame
deselects it. The "<" and ">" buttons or page down and page up select the previous and
next frame. The tiles above this view choose the axis to look along. The view below it
shows the curvature along the selected frame: above the line where the frame is round
and below it where the frame is hollow. When the file has no splines yet, small black
dots show the points to which the splines were fitted.

The editor keeps the sizes of its window and views in `editor.json` in the configuration
directory of the user, which is `~/.config/linesplan` on Linux.

You'll need [poetry](https://python-poetry.org/docs/) to play with the python module
and the easiest way to get started is then to inspect the demo notebook:

```
poetry install
poetry run jupyter notebook tests/notebooks/demo.ipynb
```
