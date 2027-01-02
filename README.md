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

Click a line in the 2D view to select it: a frame, or a waterline when looking along the
Z axis or a vertical when looking along the Y axis. To change it, click one of its
control points and drag that or move it with the arrow keys. Another click on the point
or the line deselects it. The "<" and ">" buttons or page down and page up select the
previous and next line of the same kind. The tiles above this view choose the axis to
look along. The view below it shows the curvature along the selected line: above the
line where the hull is round and below it where the hull is hollow. The view menu shows
or hides it. Its checkbox "All frames" shows the curvature of all frames as a surface
along the hull. Looking along the other axes, these are the verticals or the waterlines.
The highest peaks, 1% of the points, are cut off.

Each line has its own splines. After a change of a line, the editor moves the control
points of the lines that it crosses as little as needed, and then those of the lines
that these cross, so they all keep crossing each other. The center line stays the same.
The surface follows the frames and, between these, the waterlines and verticals.

Small black dots show the points of the line. These define the shape of the hull: the
splines only help to smooth them. A file contains both, as shown in the editor. The panel
next to the 2D view has two actions for a line that was changed: "Spline" fits the
splines to these points again and "Adjust" moves the points to the nearest points on the
splines. "Redist" moves the points of a line along its splines, so there are more of
them where the curvature is higher. After a change of the control points, this needs
"Spline" or "Adjust" first. The panel also shows the position of the selected line and
its numbers of points and control points. The view menu sets the side on which the panel
is.

When nothing is selected, the action "Add" adds an object at a distance that you
provide: a frame when looking along the X axis, a vertical along the Y axis and a
waterline along the Z axis. It follows the hull when there is one. Otherwise, it's a
straight line. Start the editor without a file to make a new lines plan. "Delete"
removes the selected line.

The editor keeps the sizes of its window and views in `editor.json` in the configuration
directory of the user, which is `~/.config/linesplan` on Linux.

You'll need [poetry](https://python-poetry.org/docs/) to play with the python module
and the easiest way to get started is then to inspect the demo notebook:

```
poetry install
poetry run jupyter notebook tests/notebooks/demo.ipynb
```
