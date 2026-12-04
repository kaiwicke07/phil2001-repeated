"""The picture: one chart of a game's payoffs. Drawing only; the numbers come
from repeated.analyze().

Row's payoff runs along x and Column's along y. The chart shows the feasible
set, every cell of the game as a point, each player's minimax value as a line,
the one-shot equilibria, which cells can be sustained at the chosen delta, and
the cell picked in the app.

The chart has one hue: blue fills a cell that is sustained; a cell that is
not is a grey ring. Both clear 3:1 contrast on the white card the chart sits
on, and they stay apart under protan, deutan and tritan simulation. Sustained
vs not is also told apart by shape (filled vs hollow), so colour never carries
a meaning alone.
"""

import math
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.text import Text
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
FIG_SIZE_COMPACT_TALL = (3.8, 5.4)   # ... and taller when there are more than 8 points to label
DPI = 110

# The page's typeface (Geist, SIL Open Font License, files in fonts/), with
# DejaVu Sans as the fallback for any glyph Geist lacks and for when the font
# files are missing.
FONT = ["DejaVu Sans"]
BOLD = dict(fontweight="bold")      # the chosen cell's label
_fonts = Path(__file__).resolve().parent / "fonts"
if _fonts.is_dir() and any(_fonts.glob("*.ttf")):
    for _f in sorted(_fonts.glob("*.ttf")):
        font_manager.fontManager.addfont(str(_f))
    FONT = ["Geist", "DejaVu Sans"]
    # Geist SemiBold (600). A cell label is plain Latin text, which Geist
    # covers, so it asks for Geist alone: DejaVu Sans has no 600 weight, and
    # looking for one there makes matplotlib print a warning.
    BOLD = dict(fontweight=600, fontfamily="Geist")

# Mark sizes (points), shared by the plot and the label placement.
DOT_OFF, EDGE_OFF = 7.5, 1.6        # cell not sustained: grey ring
DOT_ON, EDGE_ON = 8.5, 1.3          # cell sustained: blue dot
DIAMOND, EDGE_DIAMOND = 12.5, 1.8   # one-shot equilibrium
RING, EDGE_RING = 19, 1.5           # the chosen cell


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

def _tick_formatter(limit):
    """Full numbers under 10,000; 10K / 2.5M style on an axis that reaches it."""
    def fmt(v, _pos):
        if limit < 1e4:
            return rg.format_number(v)
        for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(v) >= size:
                return rg.format_number(v / size) + suffix
        return rg.format_number(v)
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


def _group_text(g, cells, sep=", "):
    if len(cells) > 3:
        return f"{len(cells)} cells"
    return sep.join(rg.cell_label(g, i, j) for i, j in cells)


def label_groups(an):
    """One label per distinct payoff point; cells on the same spot share it."""
    return [(x, y, _group_text(an.game, cells)) for x, y, cells in _groups(an)]


# ---------------------------------------------------------------------------
# Label placement: try spots around each point, keep the clearest one
# ---------------------------------------------------------------------------

# Near spots: (dx, dy) in points, with the text's horizontal and vertical alignment
_SPOTS = [(7, 5, "left", "bottom"), (7, -5, "left", "top"),
          (-7, 5, "right", "bottom"), (-7, -5, "right", "top"),
          (0, 10, "center", "bottom"), (0, -10, "center", "top"),
          (10, 0, "left", "center"), (-10, 0, "right", "center")]


def _ring(r):
    """Spots r points out in 24 directions, for a label on a leader line."""
    spots = []
    for a in np.radians(np.arange(0, 360, 15)):
        c, s = float(np.cos(a)), float(np.sin(a))
        spots.append((r * c, r * s, "left" if c > 0.3 else "right" if c < -0.3 else "center",
                      "bottom" if s > 0.3 else "top" if s < -0.3 else "center"))
    return spots


# A label moves out onto a leader line only when the near spots are crowded,
# and the farther out, the bigger the handicap. Covering a mark or being
# crossed by a minimax line costs more than any leader line.
_LEADERS = sorted(((100.0 + 3 * r, spot) for r in (16, 22, 30, 40) for spot in _ring(r)),
                  key=lambda c: c[0])
_MARK_COST = 80.0       # per pixel that a text reaches into a mark
_LINE_COST = 400.0      # per minimax line through a text
_TEXT_COST = 150.0      # per text it overlaps (plus 3 per square pixel of overlap)


def _reach(size, edge):
    """How far a mark reaches from its centre, in pixels, with 2px to spare."""
    return (size + edge) / 2 * DPI / 72 + 2


def _overlap(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def _outside(box, frame):
    """Area of box that falls outside the plotting area."""
    return box.width * box.height - _overlap(box, frame)


def _room(fig, frame):
    """Where a text may go: the plotting area, and past its right and top
    edges up to the edge of the figure (a margin with nothing in it), but not
    over the tick numbers or off the picture."""
    return _box(frame.x0, frame.y0, fig.bbox.x1 - 2, fig.bbox.y1 - 2)


def _gap(box, px, py):
    """Distance in pixels from a point to the nearest edge of a box (0 inside)."""
    dx = max(box.x0 - px, 0.0, px - box.x1)
    dy = max(box.y0 - py, 0.0, py - box.y1)
    return math.hypot(dx, dy)


def _clash(box, marks, lines, texts):
    """How badly a text box sits on the chart: reaching into marks (circles
    (x, y, reach) in pixels), crossed by minimax lines (thin boxes) and
    overlapping other texts (boxes)."""
    into = sum(max(0.0, reach - _gap(box, x, y)) for x, y, reach in marks)
    crossed = sum(1 for band in lines if _overlap(box, band) > 0)
    covered = [_overlap(box, t) for t in texts]
    return (_MARK_COST * into + _LINE_COST * crossed
            + sum(_TEXT_COST + 3 * c for c in covered if c > 0))


def _leader(px, py, box, bold):
    """The leader line from the point (px, py) to a label's box, as a segment
    (x0, y0, x1, y1) in pixels: it starts a little way out from the point,
    clear of its mark, and runs toward the middle of the box."""
    cx, cy = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
    d = math.hypot(cx - px, cy - py) or 1.0
    shrink = (12 if bold else 8) * DPI / 72
    return px + (cx - px) * shrink / d, py + (cy - py) * shrink / d, cx, cy


def _hits_box(seg, b):
    """Does the segment pass through box b? (Liang-Barsky clipping)"""
    x0, y0, x1, y1 = seg
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - b.x0), (dx, b.x1 - x0), (-dy, y0 - b.y0), (dy, b.y1 - y0)):
        if p == 0:
            if q < 0:
                return False
        elif p < 0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
        if t0 > t1:
            return False
    return True


def _seg_gap(seg, px, py):
    """Distance in pixels from a point to a segment."""
    x0, y0, x1, y1 = seg
    dx, dy = x1 - x0, y1 - y0
    t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / ((dx * dx + dy * dy) or 1.0)))
    return math.hypot(px - x0 - t * dx, py - y0 - t * dy)


def _crosses(a, b):
    """Do two segments cross?"""
    def side(x0, y0, x1, y1, x, y):
        return (x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)
    return (side(*a, *b[:2]) * side(*a, *b[2:]) < 0
            and side(*b, *a[:2]) * side(*b, *a[2:]) < 0)


def _leader_clash(seg, own, marks, texts, leaders):
    """How badly a leader line runs over other marks and texts, or across
    other leaders. (Crossing a minimax line is allowed: the thin solid leader
    reads clearly across the dashed line.)"""
    over = sum(1 for x, y, reach in marks
               if math.hypot(x - own[0], y - own[1]) > 1.0 and _seg_gap(seg, x, y) < reach - 2)
    return _TEXT_COST * (over + sum(_hits_box(seg, t) for t in texts)
                         + sum(_crosses(seg, o) for o in leaders))


def _size(fig, ax, text, **style):
    """Width and height of a text in pixels."""
    t = ax.annotate(text, (0.5, 0.5), xycoords="axes fraction", **style)
    box = t.get_window_extent(fig.canvas.get_renderer())
    t.remove()
    return box.width, box.height


def _spot_box(px, py, spot, w, h, scale=1.0):
    """The box a w x h text takes at a spot next to the pixel point (px, py)."""
    dx, dy, ha, va = spot
    x = px + scale * dx * DPI / 72 - {"left": 0.0, "center": w / 2, "right": w}[ha]
    y = py + scale * dy * DPI / 72 - {"bottom": 0.0, "center": h / 2, "top": h}[va]
    return _box(x, y, x + w, y + h)


def _place_labels(fig, ax, items, marks, lines, texts, points, size):
    """items: (x, y, text, bold), the bold one (the chosen cell's) first.
    Each label takes a spot that is clear: off the marks, the minimax lines and
    the other texts, inside the plot, and nearer its own point than any other
    point (so it can't be read as another point's label), or out on a leader
    line when the near spots are taken. A label with no clear spot is left
    off, except the bold one, which is always drawn. Labels pick in the order
    given; then each gets a second pick, now that it can see all the others,
    and one left off gets another try. Returns the labels drawn and the texts
    of those left off."""
    frame = _extent(ax, fig.canvas.get_renderer())
    room = _room(fig, frame)
    to_px = _to_px(ax)

    def style(bold):
        return dict(fontsize=size, color=INK, zorder=7, **(BOLD if bold else {}))

    jobs = []
    for x, y, text, bold in items:
        px, py = to_px((x, y))
        others = [q for q in points if math.hypot(q[0] - px, q[1] - py) > 1.0]
        jobs.append((px, py, *_size(fig, ax, text, **style(bold)), bold, others))

    def pick(job, texts, leaders):
        """The best spot: (faulty, score, spot, scale, box, leader). A clear
        spot (faulty False) always beats one that isn't."""
        px, py, w, h, bold, others = job
        k = 1.7 if bold else 1.0              # near spots clear the chosen cell's ring
        # straight above or below, also slid part of the way left or right
        # (for a point near the edge of the plot or next to a line)
        slid = [(f * w / 8 * 72 / DPI / k, dy, ha, va) for f in (-3, -2, -1, 1, 2, 3)
                for _, dy, ha, va in _SPOTS if ha == "center"]
        best = None
        for handicap, spot, scale in ([(0.0, s, k) for s in _SPOTS] + [(5.0, s, k) for s in slid]
                                      + [(c, s, 1.0) for c, s in _LEADERS]):
            if best is not None and not best[0] and best[1] <= handicap:
                break                         # (the spots left can only score worse)
            box = _spot_box(px, py, spot, w, h, scale)
            fault = (50 * _outside(box, room) + _clash(box, marks, lines, texts)
                     + _TEXT_COST * sum(_hits_box(seg, box) for seg in leaders))
            seg, soft = None, handicap + 2 * _outside(box, frame)
            if handicap >= _LEADERS[0][0]:
                seg = _leader(px, py, box, bold)
                fault += _leader_clash(seg, (px, py), marks, texts, leaders)
                soft += 60 * sum(_hits_box(seg, band) for band in lines)
            else:                             # (a leader line shows whose label it is)
                near = _gap(box, px, py) + 3.0
                fault += sum(40 * (near - _gap(box, *q)) for q in others if _gap(box, *q) < near)
            here = (fault > 0, soft + fault, spot, scale, box, seg)
            if best is None or here[:2] < best[:2]:
                best = here
            if here[1] == 0:
                break
        return best

    picks = [None] * len(jobs)

    def others_than(n):
        rest = [p for m, p in enumerate(picks) if p is not None and m != n]
        return texts + [p[4] for p in rest], [p[5] for p in rest if p[5]]

    for _round in range(2):
        for n, job in enumerate(jobs):
            p = pick(job, *others_than(n))
            if not p[0] or job[4]:
                picks[n] = p
            elif _round == 0:
                picks[n] = None
            # (in the second round a label keeps its spot from the first: that
            # is still clear, so pick() can only fail for one already left off)

    labels, left_off = [], []
    for (x, y, text, bold), p in zip(items, picks):
        if p is None:
            left_off.append(text)
            continue
        _, _, (dx, dy, ha, va), scale, _, seg = p
        leader = (dict(arrowstyle="-", color=INK_2, linewidth=0.7, shrinkA=0,
                       shrinkB=12 if bold else 8) if seg else None)
        t = ax.annotate(text, (x, y), xytext=(scale * dx, scale * dy), textcoords="offset points",
                        ha=ha, va=va, annotation_clip=False, arrowprops=leader, **style(bold))
        t.set_in_layout(False)
        labels.append(t)
    return labels, left_off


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
    in and the chosen (i, j) cell ringed. Cells that share a spot share a dot,
    filled if any of them is sustained, except that the chosen cell's dot
    shows the chosen cell's own status. compact=True draws the same chart
    narrower, for a phone screen: the text keeps its size, so it is larger
    next to the plot, and the legend takes two columns.

    Every point is labelled where a label fits clear of the marks, the minimax
    lines and the other labels, on a leader line if need be. On a crowded
    chart (a 4x4 game on a phone) a label with no clear spot is left off;
    the chosen cell's label is always drawn, so picking a cell shows which
    point it is. left_off(fig) lists any labels left off, and crowding(fig)
    lists anything that still overlaps."""
    with matplotlib.rc_context({"font.family": FONT, "axes.unicode_minus": True}):
        return _chart(an, delta, chosen, compact)


def _chart(an, delta, chosen, compact):
    g = an.game
    size = FIG_SIZE if not compact else FIG_SIZE_COMPACT if len(_groups(an)) <= 8 else FIG_SIZE_COMPACT_TALL
    fig = Figure(figsize=size, dpi=DPI, facecolor=SURFACE,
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
                marker="D", markersize=DIAMOND, markerfacecolor=SURFACE, markeredgecolor=EQUILIBRIUM,
                markeredgewidth=EDGE_DIAMOND, zorder=3)

    # cells: hollow when not sustained, filled when sustained (drawn last, on top).
    # Cells on one spot share a dot, filled if any of them is sustained; the
    # chosen cell's dot shows the chosen cell alone, so it always agrees with
    # the readout under the chart.
    ci, cj = chosen
    groups = _groups(an)

    def filled(cells):
        if (ci, cj) in cells:
            return rg.sustainable(an.sustain[(ci, cj)], delta)
        return any(rg.sustainable(an.sustain[c], delta) for c in cells)
    off = [(x, y) for x, y, cells in groups if not filled(cells)]
    on = [(x, y) for x, y, cells in groups if filled(cells)]
    if off:
        ax.plot(*zip(*off), linestyle="none", marker="o", markersize=DOT_OFF,
                markerfacecolor=SURFACE, markeredgecolor=NOT_SUSTAINED, markeredgewidth=EDGE_OFF, zorder=4)
    if on:
        ax.plot(*zip(*on), linestyle="none", marker="o", markersize=DOT_ON,
                markerfacecolor=SUSTAINED, markeredgecolor=SURFACE, markeredgewidth=EDGE_ON, zorder=4)

    # the chosen cell
    cx, cy = float(g.A[ci, cj]), float(g.B[ci, cj])
    ax.plot([cx], [cy], marker="o", markersize=RING, markerfacecolor="none",
            markeredgecolor=INK, markeredgewidth=EDGE_RING, zorder=5)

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
    # (on a phone the legend has two columns, so the diamond and the chosen
    # ring stack in one column: the extra row spacing keeps them apart)
    fig.legend(handles=handles, loc="outside lower center", ncol=2 if compact else 3, frameon=False,
               fontsize=9, labelcolor=INK_2, handletextpad=0.6, columnspacing=1.2 if compact else 1.6,
               labelspacing=1.0 if compact else 0.5)

    # labels last, once the layout has settled
    fig.canvas.draw()
    marks, lines = _marks_and_lines(ax, an, chosen)
    tags = _place_tags(fig, ax, an, marks, lines)
    renderer = fig.canvas.get_renderer()
    # (on a phone, cells that share a spot are listed one per line, to keep the label narrow)
    items = [(x, y, _group_text(g, cells, "\n" if compact else ", "), (ci, cj) in cells)
             for x, y, cells in groups]
    items.sort(key=lambda it: not it[3])          # the chosen cell picks its spot first
    to_px = _to_px(ax)
    points = [to_px((x, y)) for x, y, _ in groups] + [to_px((e.u1, e.u2)) for e in an.equilibria]
    labels, left_off = _place_labels(fig, ax, items, marks, lines, [_extent(t, renderer) for t in tags],
                                     points, 9.5 if len(groups) <= 8 else 8.5)
    # (what was placed, for crowding() and left_off())
    fig.rg_placed = dict(ax=ax, an=an, chosen=chosen, labels=labels, tags=tags, left_off=left_off)
    return fig


def _marks_and_lines(ax, an, chosen):
    """Where the marks and the minimax lines are, in pixels: marks as circles
    (x, y, reach), the two lines as thin boxes across the plot."""
    g = an.game
    to_px = _to_px(ax)
    marks = []
    for x, y, cells in _groups(an):
        px, py = to_px((x, y))
        marks.append((px, py, _reach(DOT_ON, EDGE_ON)))
        if tuple(chosen) in cells:
            marks.append((px, py, _reach(RING, EDGE_RING) + 3))   # (a wider berth: it is a big ring)
    for e in an.equilibria:
        px, py = to_px((e.u1, e.u2))
        marks.append((px, py, _reach(DIAMOND, EDGE_DIAMOND)))
    frame = _extent(ax, ax.figure.canvas.get_renderer())
    x = to_px((an.mm_row.value, 0))[0]
    y = to_px((0, an.mm_col.value))[1]
    lines = [_box(x - 2, frame.y0, x + 2, frame.y1), _box(frame.x0, y - 2, frame.x1, y + 2)]
    return marks, lines


def left_off(fig):
    """The labels a chart from payoff_chart had no clear spot for, and so left
    off (none, unless the chart is crowded: a 4x4 game on a phone)."""
    return list(fig.rg_placed["left_off"])


def crowding(fig):
    """What the label placement could not keep clear on a chart from
    payoff_chart: a list of short notes, empty when every label and minimax tag
    is clear of the marks, of the minimax lines and of each other."""
    p = fig.rg_placed
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    text_box = lambda t: _extent(t, renderer)                     # the text, not its leader
    marks, lines = _marks_and_lines(p["ax"], p["an"], p["chosen"])
    marks = [(x, y, reach - 2) for x, y, reach in marks]          # the mark itself, no margin
    lines = [_box(b.x0 + 1, b.y0, b.x1 - 1, b.y1) if b.width < b.height else
             _box(b.x0, b.y0 + 1, b.x1, b.y1 - 1) for b in lines]  # the line itself
    notes = []
    to_px = _to_px(p["ax"])
    boxes = [(f"label {t.get_text()!r}", text_box(t)) for t in p["labels"] + p["tags"]]
    for t in p["labels"]:
        if t.arrow_patch is None:
            continue
        px, py = to_px(t.xy)
        seg = _leader(px, py, text_box(t), t.get_fontweight() not in (400, "normal"))
        name = f"the leader of {t.get_text()!r}"
        if any(math.hypot(x - px, y - py) > 1.0 and _seg_gap(seg, x, y) < reach for x, y, reach in marks):
            notes.append(f"{name} runs over a mark")
        notes += [f"{name} runs over {other}" for other, box in boxes
                  if other != f"label {t.get_text()!r}" and _hits_box(seg, box)]
    boxes = []
    for kind, artists in (("label", p["labels"]), ("tag", p["tags"])):
        for t in artists:
            box = text_box(t)
            name = f"{kind} {t.get_text()!r}"
            if any(reach - _gap(box, x, y) > 0.5 for x, y, reach in marks):
                notes.append(f"{name} covers a mark")
            own = 0 if kind == "label" else 1            # a tag sits beside its own line
            if kind == "label" and any(_overlap(box, band) > 0 for band in lines):
                notes.append(f"{name} is crossed by a minimax line")
            if kind == "tag" and sum(_overlap(box, band) > 0 for band in lines) > own:
                notes.append(f"{name} is crossed by the other minimax line")
            for other, obox in boxes:
                if _overlap(box, obox) > 0:
                    notes.append(f"{name} overlaps {other}")
            boxes.append((name, box))
    return notes


def _place_tags(fig, ax, an, marks, lines):
    """Name each minimax line beside it, off the marks: near one end if there
    is room, otherwise somewhere along the line. Returns the two tags."""
    frame = _extent(ax, fig.canvas.get_renderer())
    room = _room(fig, frame)
    to_px = _to_px(ax)
    style = dict(fontsize=9, color=INK_2, zorder=6,
                 bbox=dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none", alpha=0.9))
    v_row, v_col = an.mm_row.value, an.mm_col.value
    x_row, y_col = to_px((v_row, v_col))
    along = [i / 10 for i in range(9, 0, -1)]         # after the two ends, 0.9 to 0.1 of the way
    # (where along the line as an axes fraction, spot, handicap)
    row = [(1, (5, -4, "left", "top"), 0), (1, (-5, -4, "right", "top"), 0),
           (0, (5, 4, "left", "bottom"), 0), (0, (-5, 4, "right", "bottom"), 0)]
    row += [(f, (side * 5, 0, "left" if side > 0 else "right", "center"), 30)
            for f in along for side in (1, -1)]
    col = [(1, (-4, 5, "right", "bottom"), 0), (1, (-4, -5, "right", "top"), 0),
           (0, (4, 5, "left", "bottom"), 0), (0, (4, -5, "left", "top"), 0)]
    col += [(f, (0, side * 5, "center", "bottom" if side > 0 else "top"), 30)
            for f in along for side in (1, -1)]
    tags, boxes = [], []
    for who, value, spots, vertical, other_line in (("Row's", v_row, row, True, lines[1]),
                                                    ("Column's", v_col, col, False, lines[0])):
        # one line if there is room, else in two lines, which fit where one can't
        forms = [(f"{who} minimax {rg.format_number(value)}", 0.0),
                 (f"{who}\nminimax {rg.format_number(value)}", 20.0)]
        best = None
        for text, longer in forms:
            w, h = _size(fig, ax, text, **style)
            for f, spot, handicap in spots:
                if vertical:
                    px, py = x_row, frame.y0 + f * frame.height
                else:
                    px, py = frame.x0 + f * frame.width, y_col
                box = _spot_box(px, py, spot, w, h)
                score = (handicap + longer + 50 * _outside(box, room) + 2 * _outside(box, frame)
                         + _clash(box, marks, [other_line], boxes))
                if best is None or score < best[0]:
                    best = (score, text, f, spot, box)
                if score == 0:
                    break
            if best[0] == 0:
                break
        _, text, f, (dx, dy, ha, va), box = best
        if vertical:
            xy, coords = (v_row, f), ("data", "axes fraction")
        else:
            xy, coords = (f, v_col), ("axes fraction", "data")
        t = ax.annotate(text, xy, xycoords=coords, xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va=va, **style)
        t.set_in_layout(False)
        tags.append(t)
        boxes.append(box)
    return tags


class _Box(NamedTuple):
    """A box in pixels. (Placement tries hundreds of spots, and a plain tuple
    is much quicker to make and read than a matplotlib Bbox.)"""
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0


def _box(x0, y0, x1, y1):
    return _Box(float(x0), float(y0), float(x1), float(y1))


def _to_px(ax):
    """Data coordinates to pixels, as plain floats."""
    def to_px(xy):
        x, y = ax.transData.transform(xy)
        return float(x), float(y)
    return to_px


def _extent(artist, renderer):
    """Where a text or the plot sits, as a _Box (for a label: the text, not its leader)."""
    if isinstance(artist, Text):
        if hasattr(artist, "update_positions"):
            artist.update_positions(renderer)       # (an annotation not drawn yet)
        return _box(*Text.get_window_extent(artist, renderer).extents)
    return _box(*artist.get_window_extent(renderer).extents)
