"""Splitter of which the views can be hidden"""

from pyqtgraph.Qt import QtWidgets


class Splitter(QtWidgets.QSplitter):
    """Splitter that remembers the proportions of its views while one is hidden"""

    def __init__(self, orientation, views, proportions, minimum):
        """Create splitter

        :param orientation: Direction in which the views are next to each other
        :param views: List of views
        :param proportions: List with the relative sizes of the views
        :param minimum: Minimum size of a view
        """
        super().__init__(orientation)
        for view, proportion in zip(views, proportions):
            view.setMinimumSize(minimum, minimum)
            self.addWidget(view)
            self.setStretchFactor(self.indexOf(view), proportion)
        self.setChildrenCollapsible(False)
        self._views = views
        self._hidden = []
        self.proportions = proportions

    @property
    def proportions(self):
        """Relative sizes of the views as they are when all views are visible"""
        sizes = self.sizes()
        if self._hidden or not all(sizes):
            return self._proportions
        return sizes

    @proportions.setter
    def proportions(self, proportions):
        self._proportions = proportions
        # These are scaled to the available size
        total = sum(proportions)
        self.setSizes([round(10000 * p / total) for p in proportions])

    def set_view_visible(self, view, is_visible):
        """Show or hide one of the views"""
        if is_visible == (view not in self._hidden):
            return
        proportions = self.proportions
        if is_visible:
            self._hidden.remove(view)
        else:
            self._hidden.append(view)
        view.setVisible(is_visible)
        self.proportions = proportions
