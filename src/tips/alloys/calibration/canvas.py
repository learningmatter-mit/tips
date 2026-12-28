"""Figures saved at exactly their size with nothing clipped.

The constrained layout leaves out the horizontal extent of titles and x labels (and the vertical extent of y labels), so
a long one runs past the canvas, and a tight bounding box changes the file's size.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

PAD = 0.02  # in: the margin left on a side whose content ran past the canvas


def fit(fig, rounds: int = 6) -> None:
    """Shrink the constrained layout's rectangle until the drawn content lies inside the canvas."""

    engine = fig.get_layout_engine()
    if engine is None or not hasattr(engine, "set") or "rect" not in engine.get():
        return
    width, height = fig.get_size_inches()
    left, bottom, right, top = 0.0, 0.0, 1.0, 1.0  # the layout rectangle's edges [figure fraction]
    for _ in range(rounds):
        fig.canvas.draw()
        box = fig.get_tightbbox(fig.canvas.get_renderer())  # inches
        over = (-box.x0, -box.y0, box.x1 - width, box.y1 - height)
        if max(over) <= 1e-3:
            return
        step = [(o + PAD) if o > 1e-3 else 0.0 for o in over]
        new = (left + step[0] / width, bottom + step[1] / height, right - step[2] / width, top - step[3] / height)
        if new[2] - new[0] < 0.5 or new[3] - new[1] < 0.5:
            raise ValueError(f"canvas.fit: the content overflows the {width:.2f} x {height:.2f} in canvas by "
                             f"{over} in; shorten it or enlarge the figure")
        left, bottom, right, top = new
        engine.set(rect=(left, bottom, right - left, top - bottom))
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())
    over = max(-box.x0, -box.y0, box.x1 - width, box.y1 - height)
    if over > 0.01:
        raise ValueError(f"canvas.fit: the content still overflows the canvas by {over:.3f} in")


def save(fig, path, **kwargs) -> None:
    """``fit`` the figure, then save it with the standard bounding box."""

    fit(fig)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(path, **kwargs)
