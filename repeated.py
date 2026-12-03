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
  * for each cell, the smallest discount factor delta at which the cell can be
    sustained by the threat of going back to a one-shot equilibrium forever.

Read this file first; app.py only wires controls to these functions and
plots.py only draws. tests.py checks every function against known results.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull

MIN_SIZE, MAX_SIZE = 2, 4      # strategies per player the app supports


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
    return arr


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
    """A typical payoff size, used to make tolerances scale-free."""
    return max(1.0, float(np.abs(g.A).max()), float(np.abs(g.B).max()))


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
    whose four cells sit on just two points)."""
    pts = np.column_stack([g.A.ravel(), g.B.ravel()])
    tol = 1e-9 * _scale(g)
    uniq = np.unique(np.round(pts / tol) * tol, axis=0)
    if len(uniq) == 1:
        return FeasibleSet("point", uniq)
    centered = uniq - uniq.mean(axis=0)
    _, sing, vt = np.linalg.svd(centered, full_matrices=False)
    if len(sing) < 2 or sing[1] <= 1e-9 * max(1.0, sing[0]):
        t = centered @ vt[0]                 # position along the line
        return FeasibleSet("segment", uniq[[int(np.argmin(t)), int(np.argmax(t))]])
    hull = ConvexHull(uniq)
    return FeasibleSet("polygon", uniq[hull.vertices])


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
    (M q)_i <= v for every row i, sum(q) = 1, q >= 0."""
    from scipy.optimize import linprog
    m, n = M.shape
    c = np.r_[np.zeros(n), 1.0]
    A_ub = np.c_[M, -np.ones(m)]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(m), A_eq=[np.r_[np.ones(n), 0.0]], b_eq=[1.0],
                  bounds=[(0, None)] * n + [(None, None)], method="highs")
    if not res.success:                      # cannot happen for a finite matrix
        raise RuntimeError(f"minimax linear program failed: {res.message}")
    q = np.clip(res.x[:n], 0.0, None)
    q[q < 1e-12] = 0.0
    return Minimax(float(res.x[n]), q / q.sum())


def minimax_row(g):
    """Row's minimax value: the least Column can hold Row to (Column punishes)."""
    return _hold_down(g.A)


def minimax_col(g):
    """Column's minimax value: the least Row can hold Column to (Row punishes)."""
    return _hold_down(g.B.T)


def _percent(x):
    pct = 100.0 * x
    return f"{round(pct)}%" if abs(pct - round(pct)) < 1e-6 else f"{pct:.1f}%"


def describe_mix(names, mix):
    """'D' for a pure strategy, else 'Heads 50%, Tails 50%' (zero entries left out)."""
    mix = np.asarray(mix, float)
    k = int(np.argmax(mix))
    if mix[k] >= 1 - 1e-9:
        return names[k]
    return ", ".join(f"{name} {_percent(x)}" for name, x in zip(names, mix) if x > 1e-9)
