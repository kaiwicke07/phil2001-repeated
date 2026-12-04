"""The picture: one chart of a game's payoffs. Drawing only; the numbers come
from repeated.analyze().

Row's payoff runs along x and Column's along y. The chart shows the feasible
set, every cell of the game as a point, each player's minimax value as a line,
the one-shot equilibria, which cells can be sustained at the chosen delta, and
the cell picked in the app.

Colours were checked with a colour-blind simulation against the page surface
(both hues clear 3:1 contrast and stay apart under protan, deutan and tritan
vision). Sustained vs not is also told apart by shape (filled vs hollow), so
colour never carries a meaning alone.
"""

from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import FuncFormatter, MaxNLocator

import repeated as rg

SURFACE = "#ffffff"        # the chart sits on a white card
INK = "#1d1d1b"            # labels
INK_2 = "#5f5e5a"          # axis text, minimax lines, legend
GRID = "#e8e5de"
AXIS = "#cbc7bd"
SUSTAINED = "#2463c4"      # filled dot
NOT_SUSTAINED = "#8c8980"  # hollow ring
EQUILIBRIUM = INK          # open diamond: shape, not a second hue, sets it apart

FIG_SIZE = (6.6, 5.6)
FIG_SIZE_COMPACT = (3.8, 4.4)   # phone screens: about 1:1 with the screen, so the text stays readable
DPI = 110

# The page's typeface (Geist, SIL Open Font License, files in fonts/), with
# DejaVu Sans as the fallback for any glyph Geist lacks and for when the font
# files are missing.
FONT = ["DejaVu Sans"]
_fonts = Path(__file__).resolve().parent / "fonts"
if _fonts.is_dir() and any(_fonts.glob("*.ttf")):
    for _f in sorted(_fonts.glob("*.ttf")):
        font_manager.fontManager.addfont(str(_f))
    FONT = ["Geist", "DejaVu Sans"]


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def _num(x):
    """3, 2.5, -1.33 (true minus sign), 3,000,000."""
    x = float(x)
    if abs(x - round(x)) <= 1e-9 * max(1.0, abs(x)):
        s = f"{int(round(x)):,}"
    else:
        s = f"{x:,.2f}".rstrip("0").rstrip(".")
    return s.replace("-", "−")


def _tick_formatter(limit):
    """Full numbers under 10,000; 10K / 2.5M style on an axis that reaches it."""
    def fmt(v, _pos):
        if limit < 1e4:
            return _num(v)
        for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(v) >= size:
                return _num(v / size) + suffix
        return _num(v)
    return FuncFormatter(fmt)


# ---------------------------------------------------------------------------
# Which cells share a spot
# ---------------------------------------------------------------------------

def _groups(an):
    """One entry per distinct payoff point: (x, y, [(i, j), ...]) in row-major order."""
    g = an.game
    m, n = g.shape
    tol = 1e-9 * rg._scale(g)
    groups = []
    for i in range(m):
        for j in range(n):
            x, y = float(g.A[i, j]), float(g.B[i, j])
            for grp in groups:
                if abs(grp[0] - x) <= tol and abs(grp[1] - y) <= tol:
                    grp[2].append((i, j))
                    break
            else:
                groups.append((x, y, [(i, j)]))
    return groups


def _group_text(g, cells):
    if len(cells) > 3:
        return f"{len(cells)} cells"
    return ", ".join(rg.cell_label(g, i, j) for i, j in cells)


def label_groups(an):
    """One label per distinct payoff point; cells on the same spot share it."""
    return [(x, y, _group_text(an.game, cells)) for x, y, cells in _groups(an)]


# ---------------------------------------------------------------------------
# Label placement: try a few spots around each point, keep the clearest one
# ---------------------------------------------------------------------------

# (dx, dy) in points, horizontal and vertical alignment
_SPOTS = [(7, 5, "left", "bottom"), (7, -5, "left", "top"),
          (-7, 5, "right", "bottom"), (-7, -5, "right", "top"),
          (0, 10, "center", "bottom"), (0, -10, "center", "top"),
          (10, 0, "left", "center"), (-10, 0, "right", "center")]
# farther out, joined to the point by a thin leader line; only used when the
# near spots are crowded (they start with a small handicap)
_FAR = [(dx * 2.6, dy * 2.6, ha, va) for dx, dy, ha, va in _SPOTS]
_FAR_COST = 120.0


def _overlap(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def _outside(box, frame):
    """Area of box that falls outside the plotting area."""
    return box.width * box.height - _overlap(box, frame)


def _gap(box, px, py):
    """Distance in pixels from a point to the nearest edge of a box (0 inside)."""
    dx = max(box.x0 - px, 0.0, px - box.x1)
    dy = max(box.y0 - py, 0.0, py - box.y1)
    return float(np.hypot(dx, dy))


def _place_labels(fig, ax, items, obstacles, points, size):
    """items: (x, y, text, bold). Greedy: each label takes the spot that
    overlaps least with labels already placed, the points and the frame, and
    that sits nearer its own point than any other point (so it can't be read
    as another point's label)."""
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    placed = list(obstacles)
    for x, y, text, bold in items:
        own = ax.transData.transform((x, y))
        others = [q for q in points if np.hypot(*(q - own)) > 1.0]
        best = None
        k = 1.5 if bold else 1.0              # clear the ring around the chosen cell
        for far, (dx, dy, ha, va) in [(False, s) for s in _SPOTS] + [(True, s) for s in _FAR]:
            leader = dict(arrowstyle="-", color=INK_2, linewidth=0.7, shrinkA=1, shrinkB=6) if far else None
            t = ax.annotate(text, (x, y), xytext=(k * dx, k * dy), textcoords="offset points",
                            ha=ha, va=va, fontsize=size, color=INK, zorder=7,
                            fontweight=600 if bold else 400,
                            annotation_clip=False, arrowprops=leader)
            t.set_in_layout(False)
            box = t.get_window_extent(renderer)
            score = 50 * _outside(box, frame) + sum(_overlap(box, o) for o in placed)
            score += _FAR_COST if far else 0.0
            near = _gap(box, *own) + 3.0
            score += sum(40 * (near - _gap(box, *q)) for q in others if _gap(box, *q) < near)
            if best is None or score < best[0]:
                if best is not None:
                    best[1].remove()
                best = (score, t, box)
            else:
                t.remove()
            if score == 0:
                break
        placed.append(best[2])
    return placed


# ---------------------------------------------------------------------------
# The chart
# ---------------------------------------------------------------------------

def _limits(values, frac):
    lo, hi = float(min(values)), float(max(values))
    span = hi - lo
    if span <= 1e-12 * max(1.0, abs(hi)):
        span = max(1.0, abs(hi) * 0.2)
        return lo - span, hi + span
    return lo - frac * span, hi + frac * span


def payoff_chart(an, delta, chosen, compact=False):
    """The payoff picture for an Analysis, with cells sustained at delta filled
    in and the chosen (i, j) cell ringed. compact=True draws the same chart
    narrower, for a phone screen: the text keeps its size, so it is larger
    next to the plot, and the legend takes two columns."""
    with matplotlib.rc_context({"font.family": FONT, "axes.unicode_minus": True}):
        return _chart(an, delta, chosen, compact)


def _chart(an, delta, chosen, compact):
    g = an.game
    fig = Figure(figsize=FIG_SIZE_COMPACT if compact else FIG_SIZE, dpi=DPI, facecolor=SURFACE,
                 layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    ax.set_facecolor(SURFACE)

    # frame, grid, axes text
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9, labelcolor=INK_2, pad=6, labelfontfamily=FONT)
    ax.set_xlabel("Row's payoff", fontsize=10, color=INK_2, labelpad=8)
    ax.set_ylabel("Column's payoff", fontsize=10, color=INK_2, labelpad=8)

    # limits from everything drawn
    xs = [float(v) for v in g.A.ravel()] + [e.u1 for e in an.equilibria] + [an.mm_row.value]
    ys = [float(v) for v in g.B.ravel()] + [e.u2 for e in an.equilibria] + [an.mm_col.value]
    ax.set_xlim(*_limits(xs, 0.16))
    ax.set_ylim(*_limits(ys, 0.14))
    for axis, vals in ((ax.xaxis, xs), (ax.yaxis, ys)):
        axis.set_major_locator(MaxNLocator(nbins=5 if compact else 6, steps=[1, 2, 2.5, 5, 10]))
        axis.set_major_formatter(_tick_formatter(max(abs(v) for v in vals)))

    # feasible set
    fs = an.feasible
    wash = dict(color=INK, alpha=0.06)
    edge = dict(color=INK, alpha=0.30)
    if fs.kind == "polygon":
        ax.add_patch(Polygon(fs.vertices, closed=True, facecolor=INK, alpha=0.06,
                             edgecolor="none", zorder=1))
        ax.add_patch(Polygon(fs.vertices, closed=True, fill=False, linewidth=1,
                             edgecolor=INK, alpha=0.30, joinstyle="round", zorder=1))
    elif fs.kind == "segment":
        vx, vy = fs.vertices[:, 0], fs.vertices[:, 1]
        ax.plot(vx, vy, linewidth=9, solid_capstyle="round", zorder=1, **wash)
        ax.plot(vx, vy, linewidth=1, zorder=1, **edge)
    else:
        (px, py), = fs.vertices
        ax.plot([px], [py], marker="o", markersize=30, markerfacecolor=INK, markeredgewidth=0,
                alpha=0.06, zorder=1)
        ax.plot([px], [py], marker="o", markersize=30, markerfacecolor="none",
                markeredgewidth=1, markeredgecolor=INK, alpha=0.30, zorder=1)

    # minimax lines
    line = dict(color=INK_2, linewidth=1.1, linestyle=(0, (4, 3)), zorder=2)
    ax.axvline(an.mm_row.value, **line)
    ax.axhline(an.mm_col.value, **line)
    # one-shot equilibria: open diamonds, under the cell dots
    if an.equilibria:
        ax.plot([e.u1 for e in an.equilibria], [e.u2 for e in an.equilibria], linestyle="none",
                marker="D", markersize=12.5, markerfacecolor=SURFACE, markeredgecolor=EQUILIBRIUM,
                markeredgewidth=1.8, zorder=3)

    # cells: hollow when not sustained, filled when sustained (drawn last, on top)
    groups = _groups(an)
    off = [(x, y) for x, y, cells in groups
           if not any(rg.sustainable(an.sustain[c], delta) for c in cells)]
    on = [(x, y) for x, y, cells in groups
          if any(rg.sustainable(an.sustain[c], delta) for c in cells)]
    if off:
        ax.plot(*zip(*off), linestyle="none", marker="o", markersize=7.5,
                markerfacecolor=SURFACE, markeredgecolor=NOT_SUSTAINED, markeredgewidth=1.6, zorder=4)
    if on:
        ax.plot(*zip(*on), linestyle="none", marker="o", markersize=8.5,
                markerfacecolor=SUSTAINED, markeredgecolor=SURFACE, markeredgewidth=1.3, zorder=4)

    # the chosen cell
    ci, cj = chosen
    cx, cy = float(g.A[ci, cj]), float(g.B[ci, cj])
    ax.plot([cx], [cy], marker="o", markersize=19, markerfacecolor="none",
            markeredgecolor=INK, markeredgewidth=1.5, zorder=5)

    # legend below the plot; the same six entries every time so nothing jumps
    handles = [
        Patch(facecolor=INK, alpha=0.10, edgecolor="none", label="Feasible payoffs"),
        Line2D([], [], linestyle="none", marker="o", markersize=8.5, markerfacecolor=SUSTAINED,
               markeredgecolor=SURFACE, label=f"Sustained at δ = {delta:.2f}"),
        Line2D([], [], linestyle="none", marker="o", markersize=7.5, markerfacecolor=SURFACE,
               markeredgecolor=NOT_SUSTAINED, markeredgewidth=1.6, label="Not sustained"),
        Line2D([], [], linestyle="none", marker="D", markersize=10, markerfacecolor=SURFACE,
               markeredgecolor=EQUILIBRIUM, markeredgewidth=1.8, label="One-shot equilibrium"),
        Line2D([], [], linestyle="none", marker="o", markersize=13, markerfacecolor="none",
               markeredgecolor=INK, markeredgewidth=1.5, label="Chosen cell"),
        Line2D([], [], color=INK_2, linewidth=1.1, linestyle=(0, (4, 3)), label="Minimax value"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2 if compact else 3, frameon=False,
               fontsize=9, labelcolor=INK_2, handletextpad=0.6, columnspacing=1.2 if compact else 1.6)

    # labels last, once the layout has settled
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    obstacles = []
    to_px = ax.transData.transform
    for x, y, cells in groups:
        px, py = to_px((x, y))
        r = 13 if (ci, cj) in cells else 9
        obstacles.append(_box(px - r, py - r, px + r, py + r))
    for e in an.equilibria:
        px, py = to_px((e.u1, e.u2))
        obstacles.append(_box(px - 9, py - 9, px + 9, py + 9))
    obstacles += _place_tags(fig, ax, an, obstacles)
    items = [(x, y, _group_text(g, cells), (ci, cj) in cells) for x, y, cells in groups]
    items.sort(key=lambda it: not it[3])          # the chosen cell picks its spot first
    points = [to_px((x, y)) for x, y, _ in groups] + [to_px((e.u1, e.u2)) for e in an.equilibria]
    _place_labels(fig, ax, items, obstacles, points, 9.5 if len(groups) <= 8 else 8.5)
    return fig


def _place_tags(fig, ax, an, obstacles):
    """Name each minimax line near one end, on the side with no points under it."""
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    style = dict(fontsize=9, color=INK_2, zorder=6, textcoords="offset points",
                 bbox=dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none", alpha=0.9))
    v_row, v_col = an.mm_row.value, an.mm_col.value
    tags = [
        (f"Row's minimax {_num(v_row)}", [
            ((v_row, 1), ("data", "axes fraction"), (5, -4), "left", "top"),
            ((v_row, 1), ("data", "axes fraction"), (-5, -4), "right", "top"),
            ((v_row, 0), ("data", "axes fraction"), (5, 4), "left", "bottom"),
            ((v_row, 0), ("data", "axes fraction"), (-5, 4), "right", "bottom")]),
        (f"Column's minimax {_num(v_col)}", [
            ((1, v_col), ("axes fraction", "data"), (-4, 5), "right", "bottom"),
            ((1, v_col), ("axes fraction", "data"), (-4, -5), "right", "top"),
            ((0, v_col), ("axes fraction", "data"), (4, 5), "left", "bottom"),
            ((0, v_col), ("axes fraction", "data"), (4, -5), "left", "top")]),
    ]
    boxes = []
    for text, spots in tags:
        best = None
        for xy, coords, off, ha, va in spots:
            t = ax.annotate(text, xy, xycoords=coords, xytext=off, ha=ha, va=va, **style)
            t.set_in_layout(False)
            box = t.get_window_extent(renderer)
            score = 50 * _outside(box, frame) + sum(_overlap(box, o) for o in obstacles + boxes)
            if best is None or score < best[0]:
                if best is not None:
                    best[1].remove()
                best = (score, t, box)
            else:
                t.remove()
            if score == 0:
                break
        boxes.append(best[2])
    return boxes


def _box(x0, y0, x1, y1):
    from matplotlib.transforms import Bbox
    return Bbox([[x0, y0], [x1, y1]])
