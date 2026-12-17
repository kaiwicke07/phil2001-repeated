"""
repeated.py: the MODEL for the repeated-game analyzer (no plotting, no UI).

A two-player game in "bimatrix" form: Row picks a row i, Column picks a column j,
Row gets A[i, j] and Column gets B[i, j]. This file computes everything the app
shows about playing that game over and over:

  * payoff points and the feasible set (every average payoff the players could
    reach by mixing over cells),
  * each player's minimax value (the lowest payoff the other player can hold
    them to, using mixed strategies),
  * the one-shot Nash equilibria,
  * for each cell, every discount factor delta at which the cell can be
    sustained by the threat of going back to a one-shot equilibrium forever
    (usually "from the smallest delta up", but some cells hold only in a band).

Read this file first; app.py only wires controls to these functions and
plots.py only draws. tests.py checks every function against known results.
"""
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.spatial import ConvexHull

MIN_SIZE, MAX_SIZE = 2, 4      # strategies per player the app supports
# Payoffs are kept within a trillion either way: far beyond any game in the
# course, and enough to keep the minimax solver and the hull routine within
# range, so the page never breaks (and no payoff prints as 300 digits). It
# doesn't make every game exact: tolerances scale with the largest payoff, so
# a game with a huge common offset and tiny differences can still lose
# precision (the PD plus 1e10 shows (C, C) at delta 0).
MAX_PAYOFF = 1e12
_RANGE = f"between −{MAX_PAYOFF:,.0f} and {MAX_PAYOFF:,.0f}"


# ---------------------------------------------------------------------------
# Games
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Game:
    """A two-player game. A[i, j] is Row's payoff, B[i, j] is Column's."""
    A: np.ndarray
    B: np.ndarray
    row_names: tuple
    col_names: tuple
    name: str = ""

    @property
    def shape(self):
        return self.A.shape


def _as_payoffs(M, who):
    """Turn a nested list into a float matrix, refusing blanks and non-numbers."""
    rows = [list(r) for r in M]
    for r in rows:
        for x in r:
            if x is None:
                raise ValueError(f"{who}: every payoff needs a number (one is blank).")
    try:
        arr = np.array(rows, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{who}: every payoff has to be a number.") from None
    if arr.ndim != 2:
        raise ValueError(f"{who}: payoffs must form a table (rows of equal length).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{who}: payoffs must be ordinary numbers (not infinite or blank).")
    if np.any(np.abs(arr) > MAX_PAYOFF):
        raise ValueError(f"{who}: keep every payoff {_RANGE}.")
    return arr


def read_payoffs(row_texts, col_texts, row_names, col_names):
    """Read the app's payoff boxes (text, one per player per cell) into two
    float tables. Refuses an empty box, a non-number or a number beyond
    MAX_PAYOFF with a message that names the player and the cell, so the
    student knows which box to fix."""
    tables = []
    for who, texts in (("Row", row_texts), ("Column", col_texts)):
        table = []
        for i, row in enumerate(texts):
            out = []
            for j, raw in enumerate(row):
                where = f"{who}'s payoff in ({row_names[i]}, {col_names[j]})"
                text = "" if raw is None else str(raw).strip().replace("−", "-")
                if not text:
                    raise ValueError(f"{where} is empty. Every box needs a number.")
                try:
                    x = float(text)
                except ValueError:
                    raise ValueError(f"{where} isn't a number: “{text}”.") from None
                if not np.isfinite(x):
                    raise ValueError(f"{where} has to be an ordinary number, not “{text}”.")
                if abs(x) > MAX_PAYOFF:
                    raise ValueError(f"{where} is too big. Keep payoffs {_RANGE}.")
                out.append(x)
            table.append(out)
        tables.append(np.array(table, dtype=float))
    return tables[0], tables[1]


def payoff_text(x):
    """What a payoff box shows for x: the shortest text that read_payoffs reads
    back as exactly x ("3", "2.5", "0.1", "12345678901", "1e-07"), so applying
    the form again never changes a payoff."""
    s = repr(float(x))
    return s[:-2] if s.endswith(".0") else s


def make_game(A, B, row_names=None, col_names=None, name=""):
    """Build a Game, checking the input. Raises ValueError with a plain message."""
    A = _as_payoffs(A, "Row's payoffs")
    B = _as_payoffs(B, "Column's payoffs")
    if A.shape != B.shape:
        raise ValueError("Row's and Column's payoff tables must be the same size.")
    m, n = A.shape
    for count, who in ((m, "Row"), (n, "Column")):
        if not MIN_SIZE <= count <= MAX_SIZE:
            raise ValueError(f"{who} needs between {MIN_SIZE} and {MAX_SIZE} strategies.")
    row_names = tuple(row_names) if row_names is not None else tuple(f"Row {k + 1}" for k in range(m))
    col_names = tuple(col_names) if col_names is not None else tuple(f"Col {k + 1}" for k in range(n))
    if len(row_names) != m or len(col_names) != n:
        raise ValueError("There must be one name per strategy.")
    A.setflags(write=False)
    B.setflags(write=False)
    return Game(A, B, row_names, col_names, name)


# The two games named in Prof. Smead's check for Project 5.
EXAMPLES = {
    "Prisoner's Dilemma": make_game(
        [[3, 0], [5, 1]], [[3, 5], [0, 1]], ("C", "D"), ("C", "D"),
        "Prisoner's Dilemma"),
    "Matching Pennies": make_game(
        [[1, -1], [-1, 1]], [[-1, 1], [1, -1]], ("Heads", "Tails"), ("Heads", "Tails"),
        "Matching Pennies"),
}


def cell_label(g, i, j):
    """'(C, D)': Row's strategy, then Column's."""
    return f"({g.row_names[i]}, {g.col_names[j]})"


def resize(g, m, n):
    """The same game with m rows and n columns: kept cells keep their payoffs,
    new cells start at 0, new strategies get default names."""
    A = np.zeros((m, n))
    B = np.zeros((m, n))
    km, kn = min(m, g.shape[0]), min(n, g.shape[1])
    A[:km, :kn] = g.A[:km, :kn]
    B[:km, :kn] = g.B[:km, :kn]
    rows = tuple(g.row_names[k] if k < g.shape[0] else f"Row {k + 1}" for k in range(m))
    cols = tuple(g.col_names[k] if k < g.shape[1] else f"Col {k + 1}" for k in range(n))
    return make_game(A, B, rows, cols, "")


def _scale(g):
    """What tolerances are measured against: the spread of the payoffs (largest
    minus smallest, for the player whose payoffs spread most), so a game, the
    same game times 1e-10 or 1e10, and the same game plus 1e10 all get the same
    answers. (Using the largest payoff size instead made the PD + 1e10 read
    (C, C) as needing delta 0.) It never drops below 1e-5 of the largest payoff
    size, which stays well above float rounding at that size; 1 when every
    payoff is equal."""
    spread = max(float(np.ptp(g.A)), float(np.ptp(g.B)))
    size = max(float(np.abs(g.A).max()), float(np.abs(g.B).max()))
    return max(spread, 1e-5 * size) or 1.0


# ---------------------------------------------------------------------------
# Feasible set
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeasibleSet:
    """The convex hull of the payoff points. kind is "point", "segment" or
    "polygon"; vertices are in order (counter-clockwise for a polygon)."""
    kind: str
    vertices: np.ndarray


def feasible_set(g):
    """Every payoff pair the players can reach by mixing over cells.

    It is the convex hull of the cell payoff points. scipy's ConvexHull needs a
    2-D cloud, so the degenerate shapes are handled first: all points equal (a
    single point) and all points on one line (a segment, e.g. Matching Pennies,
    whose four cells sit on just two points).

    The work is done on the points shifted so the smallest payoffs sit at 0
    and divided by the payoff spread, so they lie in [0, 1] and one tolerance
    fits every game, huge, tiny or offset by 1e10; the vertices are mapped
    back at the end."""
    raw = np.column_stack([g.A.ravel(), g.B.ravel()])
    origin = raw.min(axis=0)
    size = float(np.ptp(raw, axis=0).max()) or 1.0   # the spread alone: same points, same answer, any offset
    pts = (raw - origin) / size
    uniq = np.unique(np.round(pts / 1e-9) * 1e-9, axis=0)
    back = lambda P: origin + P * size        # noqa: E731
    if len(uniq) == 1:
        return FeasibleSet("point", back(uniq))
    centered = uniq - uniq.mean(axis=0)
    _, sing, vt = np.linalg.svd(centered, full_matrices=False)
    if len(sing) < 2 or sing[1] <= 1e-9 * sing[0]:   # (sing[0] > 0: the points differ)
        t = centered @ vt[0]                 # position along the line
        return FeasibleSet("segment", back(uniq[[int(np.argmin(t)), int(np.argmax(t))]]))
    hull = ConvexHull(uniq)
    return FeasibleSet("polygon", back(uniq[hull.vertices]))


# ---------------------------------------------------------------------------
# Minimax values (over mixed strategies)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Minimax:
    """value: the lowest payoff one player can be held to.
    punisher_mix: the other player's mixed strategy that does it."""
    value: float
    punisher_mix: np.ndarray


def _hold_down(M):
    """min over q of max over rows i of (M q)_i, as a linear program.

    M[i, j] is the punished player's payoff when they play i and the punisher
    plays j. The punisher picks a mixture q; the punished player answers with
    their best row. Variables (q_1..q_n, v): minimize v subject to
    (M q)_i <= v for every row i, sum(q) = 1, q >= 0.

    The program is solved on the payoffs rescaled into [0, 1] and the value
    mapped back. The solver's tolerances are absolute, so this keeps huge
    and tiny payoffs as exact as ordinary ones; the best mixture q is the
    same, since a positive rescaling of the payoffs doesn't change it."""
    from scipy.optimize import linprog
    m, n = M.shape
    lo, hi = float(M.min()), float(M.max())
    span = hi - lo if hi > lo else 1.0
    c = np.r_[np.zeros(n), 1.0]
    A_ub = np.c_[(M - lo) / span, -np.ones(m)]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(m), A_eq=[np.r_[np.ones(n), 0.0]], b_eq=[1.0],
                  bounds=[(0, None)] * n + [(None, None)], method="highs")
    if not res.success:                      # cannot happen for a finite matrix
        raise RuntimeError(f"minimax linear program failed: {res.message}")
    q = np.clip(res.x[:n], 0.0, None)
    q[q < 1e-12] = 0.0
    return Minimax(lo + span * float(res.x[n]), q / q.sum())


def minimax_row(g):
    """Row's minimax value: the least Column can hold Row to (Column punishes)."""
    return _hold_down(g.A)


def minimax_col(g):
    """Column's minimax value: the least Row can hold Column to (Row punishes)."""
    return _hold_down(g.B.T)


def _percent(x):
    """A mixture weight as a percent: '50%', '33.3%'. A weight that is not 0
    or 1 but would print as 0.0% or 100.0% says 'under 0.1%' or 'over 99.9%'
    instead, so a real mixture never reads like a pure strategy. (1e-7
    percent is describe_mix's tolerance of 1e-9.)"""
    pct = 100.0 * x
    if 1e-7 < pct < 0.05:
        return "under 0.1%"
    if 99.95 <= pct < 100 - 1e-7:
        return "over 99.9%"
    return f"{round(pct)}%" if abs(pct - round(pct)) < 1e-6 else f"{pct:.1f}%"


def describe_mix(names, mix):
    """'D' for a pure strategy, else 'Heads 50%, Tails 50%' (zero entries left out)."""
    mix = np.asarray(mix, float)
    k = int(np.argmax(mix))
    if mix[k] >= 1 - 1e-9:
        return names[k]
    return ", ".join(f"{name} {_percent(x)}" for name, x in zip(names, mix) if x > 1e-9)


# ---------------------------------------------------------------------------
# One-shot Nash equilibria (vertex enumeration)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Equilibrium:
    """A one-shot Nash equilibrium: Row mixes p, Column mixes q, payoffs (u1, u2)."""
    p: np.ndarray
    q: np.ndarray
    u1: float
    u2: float
    pure: bool


def _normalize(M):
    """Rescale payoffs into [1, 2]. A positive affine change of one player's
    payoffs leaves the equilibria unchanged, and positive entries are what the
    best-response polytopes below need."""
    lo, hi = float(M.min()), float(M.max())
    return np.ones_like(M) if hi - lo <= 0 else 1.0 + (M - lo) / (hi - lo)


def _vertices(G, h, tol=1e-9):
    """Vertices of the polytope {z : G z <= h} with their labels (the indices of
    the constraints that hold with equality). Brute force: every vertex is where
    `dim` constraints meet. Cheap for games up to 4x4 (at most 70 subsets)."""
    from itertools import combinations
    dim = G.shape[1]
    found = {}
    for S in combinations(range(len(G)), dim):
        S = list(S)
        try:
            z = np.linalg.solve(G[S], h[S])
        except np.linalg.LinAlgError:
            continue
        slack = h - G @ z
        if slack.min() < -tol:
            continue
        key = tuple(np.round(z, 9))
        if key not in found:
            found[key] = (z, frozenset(np.flatnonzero(np.abs(slack) <= tol).tolist()))
    return list(found.values())


def nash_equilibria(g, tol=1e-9):
    """Every extreme Nash equilibrium of the one-shot game, pure and mixed.

    Method: vertex enumeration of the best-response polytopes (Avis, Rosenberg,
    Savani & von Stengel 2010). With payoffs made positive,
        P = {x >= 0 : B^T x <= 1}   (Row's side, x in R^m)
        Q = {y >= 0 : A y   <= 1}   (Column's side, y in R^n)
    Label k means "row k is unplayed or a best response" (k < m) and likewise
    for columns (k >= m). A pair of nonzero vertices whose labels together cover
    every strategy is an equilibrium after normalizing x and y to probabilities.
    This finds the extreme equilibria even in degenerate games (where whole
    segments of equilibria exist); see has_continuum."""
    A, B = _normalize(g.A), _normalize(g.B)
    m, n = g.shape
    P = _vertices(np.r_[-np.eye(m), B.T], np.r_[np.zeros(m), np.ones(n)], tol)
    Q = _vertices(np.r_[A, -np.eye(n)], np.r_[np.ones(m), np.zeros(n)], tol)
    every = frozenset(range(m + n))
    eqs = {}
    for x, lx in P:
        if x.sum() <= tol:
            continue                         # the origin is not an equilibrium
        for y, ly in Q:
            if y.sum() <= tol or (lx | ly) != every:
                continue
            p, q = x / x.sum(), y / y.sum()
            pure = p.max() >= 1 - 1e-9 and q.max() >= 1 - 1e-9
            if pure:
                p, q = np.eye(m)[int(np.argmax(p))], np.eye(n)[int(np.argmax(q))]
            key = tuple(np.round(np.r_[p, q], 9))
            if key not in eqs:
                a0, b0 = float(g.A.min()), float(g.B.min())   # measured from the smallest payoff, so a
                # huge common offset (PD + 1e10) adds no rounding error to a mixed equilibrium's payoff
                eqs[key] = Equilibrium(p, q, a0 + float(p @ (g.A - a0) @ q), b0 + float(p @ (g.B - b0) @ q),
                                       bool(pure))

    def order(e):
        if e.pure:                           # pure ones first, row by row
            return (0, int(np.argmax(e.p)), int(np.argmax(e.q)), ())
        return (1, int((e.p > 1e-9).sum() + (e.q > 1e-9).sum()), 0,
                tuple(-np.round(np.r_[e.p, e.q], 9)))
    return sorted(eqs.values(), key=order)


def is_nash(g, p, q, tol=1e-9):
    """True if neither player can gain more than tol by switching to a pure strategy."""
    t = tol * _scale(g)
    p, q = np.asarray(p, float), np.asarray(q, float)
    A, B = g.A - g.A.min(), g.B - g.B.min()   # measured from the smallest payoff (offset-proof)
    return bool((A @ q).max() <= p @ A @ q + t and (p @ B).max() <= p @ B @ q + t)


def has_continuum(g, eqs, tol=1e-9):
    """True if the game has infinitely many equilibria (a degenerate game).

    Equilibria then come in convex blocks, and the segment between two extreme
    equilibria of the same block is made of equilibria too. So test the points
    one third and two thirds of the way along each pair: both must be
    equilibria and neither may be a listed (isolated) one. Checking two interior
    points avoids a false alarm when an isolated mixed equilibrium happens to sit
    exactly halfway between two others (pure coordination games)."""
    listed = {tuple(np.round(np.r_[e.p, e.q], 7)) for e in eqs}
    for a in range(len(eqs)):
        for b in range(a + 1, len(eqs)):
            E, F = eqs[a], eqs[b]
            inside = True
            for t in (1 / 3, 2 / 3):
                p, q = (1 - t) * E.p + t * F.p, (1 - t) * E.q + t * F.q
                if not is_nash(g, p, q, tol) or tuple(np.round(np.r_[p, q], 7)) in listed:
                    inside = False
                    break
            if inside:
                return True
    return False


def describe_eq(g, e):
    """'(D, D)' for a pure equilibrium, else each player's mixture."""
    if e.pure:
        return cell_label(g, int(np.argmax(e.p)), int(np.argmax(e.q)))
    return f"Row: {describe_mix(g.row_names, e.p)} · Column: {describe_mix(g.col_names, e.q)}"


# ---------------------------------------------------------------------------
# Smallest sustaining delta (Nash reversion, "grim trigger")
# ---------------------------------------------------------------------------

def _player_band(cell, dev, threat, t, tol):
    """The deltas at which one player would rather stay in the cell than deviate.

    With average payoffs, staying is worth `cell` every round. The best
    deviation pays `dev` today (the player's best payoff from switching
    strategy, the cell itself left out), then the threat `threat` forever:
    (1 - delta) * dev + delta * threat. Staying is at least as good when
        cell - dev >= delta * (threat - dev).
    That is linear in delta, so the answer is one interval (lo, hi) inside
    [0, 1), with hi = 1 meaning "every delta below 1", or None if empty:
      threat < dev: a lower end, delta >= (dev - cell) / (dev - threat)
      threat > dev: an upper end, delta <= (cell - dev) / (threat - dev).
        Here the player likes the threat better than their best deviation,
        so once delta is high enough they deviate ON PURPOSE to set it off.
      threat = dev: every delta if the cell is at least dev, else none."""
    if dev is None:                            # one strategy: nothing to deviate to
        return 0.0, 1.0
    if threat < dev - t:
        lo = float((dev - cell) / (dev - threat))
        return (max(lo, 0.0), 1.0) if lo < 1 - tol else None
    if threat > dev + t:
        hi = float((cell - dev) / (threat - dev))
        return (0.0, min(hi, 1.0)) if hi >= -tol else None
    return (0.0, 1.0) if cell >= dev - t else None


def delta_band(g, i, j, e, tol=1e-9):
    """The deltas at which cell (i, j) is sustained by the threat of playing the
    one-shot equilibrium e forever after anyone deviates: an interval (lo, hi),
    lo <= delta <= hi, with hi = 1 meaning "for every delta from lo up", or None.

    Both players' intervals must hold, so it is their overlap. A cell can hold
    in a band only, when a player likes e better than the cell: e.g. Smead's
    A = [[2, 0], [0, 3]], B = [[2, 3], [0, 1]], cell (0, 0) holds for
    1/2 <= delta <= 2/3 (Column needs delta >= 1/2 not to switch; above 2/3
    Row would rather switch to set off the threat, which pays Row 3)."""
    t = tol * _scale(g)
    m, n = g.shape
    row_dev = max(g.A[k, j] for k in range(m) if k != i) if m > 1 else None
    col_dev = max(g.B[i, k] for k in range(n) if k != j) if n > 1 else None
    lo, hi = 0.0, 1.0
    for cell, dev, threat in ((g.A[i, j], row_dev, e.u1), (g.B[i, j], col_dev, e.u2)):
        band = _player_band(cell, dev, threat, t, tol)
        if band is None:
            return None
        lo, hi = max(lo, band[0]), min(hi, band[1])
    if lo > hi + tol or lo >= 1 - tol:
        return None
    return lo, max(hi, lo)


def delta_threshold(g, i, j, e, tol=1e-9):
    """The smallest delta at which threat e sustains cell (i, j), or None."""
    band = delta_band(g, i, j, e, tol)
    return None if band is None else band[0]


@dataclass(frozen=True)
class Sustain:
    delta: float | None          # smallest delta that sustains the cell; None: never
    threat: "Equilibrium | None"  # the equilibrium that sustains it from that delta
    bands: tuple = ()            # ((lo, hi, threat), ...): sustained for lo <= delta <= hi
                                 # (hi = 1: every delta from lo up), merged, in order


def smallest_delta(g, i, j, eqs, tol=1e-9):
    """Every delta at which some one-shot equilibrium sustains the cell.

    Each threat gives one interval; the cell is sustained wherever any of them
    holds, so the result is their union, merged into separate bands. delta is
    the bottom of the lowest band and threat the equilibrium that gives it
    (ties go to the earlier one)."""
    found = []
    for e in eqs:
        band = delta_band(g, i, j, e, tol)
        if band is not None:
            found.append((band[0], band[1], e))
    if not found:
        return Sustain(None, None, ())
    found.sort(key=lambda b: b[0])          # stable: ties keep the earlier equilibrium
    merged = [list(found[0])]
    for lo, hi, e in found[1:]:
        if lo <= merged[-1][1] + tol:        # overlaps or touches the last band
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi, e])
    bands = tuple((lo, hi, e) for lo, hi, e in merged)
    return Sustain(bands[0][0], bands[0][2], bands)


def sustainable(s, delta, tol=1e-9):
    """Sustained at delta: delta lies in one of the bands (weak inequalities).
    A Sustain built with no bands means 'from s.delta up'."""
    if s.delta is None:
        return False
    if not s.bands:
        return delta >= s.delta - tol
    return any(lo - tol <= delta <= hi + tol for lo, hi, _ in s.bands)


def capped(s, tol=1e-9):
    """True if the cell stops being sustained somewhere below delta = 1."""
    return s.delta is not None and bool(s.bands) and s.bands[-1][1] < 1 - tol


def nice_fraction(x, max_den=12, tol=1e-9):
    """'1/2' if x is a simple fraction (denominator up to max_den), else None."""
    f = Fraction(float(x)).limit_denominator(max_den)
    if abs(float(f) - x) > tol:
        return None
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def format_number(x):
    """A payoff or minimax value as the app and the chart print it: 3, 2.5,
    −1.33 (true minus sign, at most 2 decimals), 3,000,000."""
    x = float(x)
    if abs(x - round(x)) <= 1e-9 * max(1.0, abs(x)):
        s = f"{int(round(x)):,}"
    else:
        s = f"{x:,.2f}".rstrip("0").rstrip(".")
    if s == "-0":                     # a tiny negative number rounds to plain 0
        s = "0"
    return s.replace("-", "−")


def format_delta(x):
    """The smallest delta as the readout shows it: '0', '1/2 (0.50)',
    '1/3 (0.333)', or '0.372' when there is no simple fraction.

    The decimal must never fall on the wrong side of a slider stop (0.00,
    0.01, ..., 0.99), or the readout would say "Not sustained" at the very
    number it shows. So two decimals are used only when they are exact or
    round up, and stay below 1 (1/2 as 0.50, 2/3 as 0.67). A simple fraction
    off the 0.01 grid gets three: k/d with d <= 12 is at least 1/1200 from
    every stop, so rounding at three places never crosses one (1/3 as
    0.333). Anything else is rounded UP at three places (0.3713 as 0.372),
    with more places if that would print 1.000 (0.9995 stays 0.9995)."""
    if abs(x) <= 1e-9:
        return "0"
    f = nice_fraction(x)
    fraction = f if f and "/" in f else None
    if x - 1e-9 <= round(x, 2) < 1:         # exact at two places, or rounds up
        dec = f"{x:.2f}"
    elif fraction:
        dec = f"{x:.3f}"
    else:
        places = 3
        up = math.ceil(x * 10**places - 1e-6) / 10**places
        while up >= 1 and places < 9:
            places += 1
            up = math.ceil(x * 10**places - 1e-6) / 10**places
        dec = f"{up:.{places}f}"
    return f"{fraction} ({dec})" if fraction else dec


def format_delta_upper(x):
    """The top of a band, shown so the slider agrees with it: the mirror of
    format_delta. Two decimals only when exact or rounding DOWN (3/4 as 0.75),
    a simple fraction off the grid gets three (2/3 as 0.667, still between
    0.66 and 0.67), anything else is rounded DOWN at three places."""
    f = nice_fraction(x)
    fraction = f if f and "/" in f else None
    if round(x, 2) <= x + 1e-9:              # exact at two places, or rounds down
        dec = f"{x:.2f}"
    elif fraction:
        dec = f"{x:.3f}"
    else:
        places = 3
        down = math.floor(x * 10**places + 1e-6) / 10**places
        while down <= 0 and places < 9:
            places += 1
            down = math.floor(x * 10**places + 1e-6) / 10**places
        dec = f"{down:.{places}f}"
    return f"{fraction} ({dec})" if fraction else dec


def band_text(s):
    """The deltas where the cell is sustained, in words: '1/2 (0.50) to
    2/3 (0.667)', or 'from 0.3 up'; bands joined by 'or'."""
    parts = []
    for lo, hi, _ in s.bands:
        if hi >= 1 - 1e-9:
            parts.append(f"from {format_delta(lo)} up")
        else:
            parts.append(f"{format_delta(lo)} to {format_delta_upper(hi)}")
    return " or ".join(parts)


# ---------------------------------------------------------------------------
# Everything at once
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Analysis:
    game: Game
    feasible: FeasibleSet
    mm_row: Minimax
    mm_col: Minimax
    equilibria: list
    continuum: bool
    sustain: dict                 # (i, j) -> Sustain


def analyze(g):
    """All the numbers the app shows, computed once per game."""
    eqs = nash_equilibria(g)
    m, n = g.shape
    return Analysis(
        game=g,
        feasible=feasible_set(g),
        mm_row=minimax_row(g),
        mm_col=minimax_col(g),
        equilibria=eqs,
        continuum=has_continuum(g, eqs),
        sustain={(i, j): smallest_delta(g, i, j, eqs) for i in range(m) for j in range(n)},
    )
