"""Digest of everything a figure draws except its text (titles, axis labels, legend entry `Base N=1`).

Used to prove a text-only change: the digest of every raw3 figure is pinned from the code before the change."""
import hashlib

import numpy as np
from matplotlib.collections import LineCollection


def _numbers(values):
    return [None if not np.isfinite(v) else round(float(v), 9) for v in np.asarray(values, dtype=float).ravel()]


def figure_data(fig):
    """Plain data of a figure: bars, lines, collections, limits, ticks, legend entries (not titles or labels)."""
    axes = []
    for ax in fig.axes:
        axes.append({
            "bars": [[_numbers([p.get_x(), p.get_y(), p.get_width(), p.get_height()])] for p in ax.patches],
            "lines": [[_numbers(l.get_xdata()), _numbers(l.get_ydata()), l.get_linestyle(), l.get_label()
                       if not l.get_label().startswith("Base (N=1)") and l.get_label() != "Base N=1" else "base-line"]
                      for l in ax.get_lines()],
            "segments": [[_numbers(s) for s in c.get_segments()] for c in ax.collections
                         if isinstance(c, LineCollection)],
            "paths": [[_numbers(p.vertices) for p in c.get_paths()] for c in ax.collections
                      if not isinstance(c, LineCollection)],
            "xlim": _numbers(ax.get_xlim()), "ylim": _numbers(ax.get_ylim()),
            "scales": [ax.get_xscale(), ax.get_yscale()],
            "xticks": [t.get_text() for t in ax.get_xticklabels()],
            "panel": ax.get_title() if len(fig.axes) > 1 else "",
            "legend": [t.get_text().replace("Base (N=1)", "Base N=1") for t in ax.get_legend().get_texts()]
            if ax.get_legend() else [],
        })
    legends = [[t.get_text().replace("Base (N=1)", "Base N=1") for t in l.get_texts()] for l in fig.legends]
    return {"axes": axes, "legends": legends, "size": _numbers(fig.get_size_inches())}


def digest(fig):
    return hashlib.sha256(repr(figure_data(fig)).encode()).hexdigest()
