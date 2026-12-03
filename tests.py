"""
tests.py: correctness checks for the repeated-game analyzer.

Each check compares the model with a result you can derive by hand or get from
an independent source. Run `python tests.py`; every line should start [PASS].
The Pages deploy runs this file and stops on a failure, so a wrong number never
reaches students. Lines starting "CHECK" are Prof. Smead's checks for Project 5.

Random games are drawn from fixed seeds, so every run is identical.
"""
import numpy as np

import repeated as rg


def approx(a, b, tol=1e-6):
    return bool(np.abs(np.asarray(a, float) - np.asarray(b, float)).max() < tol)


def check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    return bool(cond)


def raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    except Exception:
        return False
    return False


PD = rg.EXAMPLES["Prisoner's Dilemma"]
MP = rg.EXAMPLES["Matching Pennies"]


def model_checks():
    ok = True
    pd, mp = PD, MP
    ok &= check("examples: PD payoffs are 5, 3, 1, 0",
                approx(pd.A, [[3, 0], [5, 1]]) and approx(pd.B, [[3, 5], [0, 1]]))
    ok &= check("examples: Matching Pennies payoffs",
                approx(mp.A, [[1, -1], [-1, 1]]) and approx(mp.B, [[-1, 1], [1, -1]]))
    ok &= check("examples: the app opens on the PD",
                list(rg.EXAMPLES)[0] == "Prisoner's Dilemma" and len(rg.EXAMPLES) == 2)
    ok &= check("cell label", rg.cell_label(pd, 0, 1) == "(C, D)")

    for bad in ([[1, None], [0, 1]], [[1, float("nan")], [0, 1]], [[1, float("inf")], [0, 1]]):
        ok &= check(f"make_game rejects {bad}",
                    raises(ValueError, rg.make_game, bad, [[0, 0], [0, 0]]))
    ok &= check("make_game rejects 1x2 and 5x2",
                raises(ValueError, rg.make_game, [[1, 2]], [[1, 2]])
                and raises(ValueError, rg.make_game, [[0, 0]] * 5, [[0, 0]] * 5))
    ok &= check("make_game rejects mismatched shapes",
                raises(ValueError, rg.make_game, [[0, 0], [0, 0]], [[0, 0, 0], [0, 0, 0]]))
    g = rg.make_game([[1, 2], [3, 4]], [[0, 0], [0, 0]])
    ok &= check("make_game default names",
                g.row_names == ("Row 1", "Row 2") and g.col_names == ("Col 1", "Col 2"))

    g3 = rg.resize(pd, 3, 2)
    ok &= check("resize keeps payoffs, new cells 0, names",
                approx(g3.A[:2], pd.A) and approx(g3.A[2], [0, 0]) and approx(g3.B[2], [0, 0])
                and g3.row_names == ("C", "D", "Row 3") and g3.col_names == ("C", "D"))
    ok &= check("resize down keeps the top-left block", approx(rg.resize(g3, 2, 2).B, pd.B))

    f = rg.feasible_set(pd)
    ok &= check("PD feasible set is a quadrilateral through the 4 cell points",
                f.kind == "polygon" and len(f.vertices) == 4)
    fm = rg.feasible_set(mp)
    ok &= check("Matching Pennies feasible set is the segment (1,-1)-(-1,1)",
                fm.kind == "segment"
                and sorted(map(tuple, np.round(fm.vertices, 9).tolist())) == [(-1, 1), (1, -1)])
    flat = rg.make_game([[2, 2], [2, 2]], [[2, 2], [2, 2]])
    ok &= check("all-equal game: feasible set is a point",
                rg.feasible_set(flat).kind == "point")
    col = rg.make_game([[0, 1], [2, 2]], [[0, 1], [2, 2]])
    fc = rg.feasible_set(col)
    ok &= check("collinear points: feasible set is the segment (0,0)-(2,2)",
                fc.kind == "segment"
                and sorted(map(tuple, np.round(fc.vertices, 9).tolist())) == [(0, 0), (2, 2)])
    return ok


def _random_game(rng, low=-9, high=9, integer=True):
    m, n = rng.integers(2, 5, size=2)
    draw = (lambda: rng.integers(low, high + 1, size=(m, n))) if integer else \
        (lambda: rng.uniform(low, high, size=(m, n)))
    return rg.make_game(draw(), draw())


def _maxmin(M):
    """Independent check: max over p of min over columns of (p^T M)_j, solved as
    its own linear program. By the minimax theorem this equals min-max."""
    from scipy.optimize import linprog
    m, n = M.shape
    # variables (p_1..p_m, w): maximize w  s.t.  w <= (p^T M)_j for all j, sum p = 1
    c = np.r_[np.zeros(m), -1.0]
    A_ub = np.c_[-M.T, np.ones(n)]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n), A_eq=[np.r_[np.ones(m), 0.0]], b_eq=[1.0],
                  bounds=[(0, None)] * m + [(None, None)], method="highs")
    return -res.fun


def minimax_checks():
    ok = True
    pd, mp = PD, MP
    ok &= check("CHECK PD: Row's minimax value is 1", approx(rg.minimax_row(pd).value, 1))
    ok &= check("CHECK PD: Column's minimax value is 1", approx(rg.minimax_col(pd).value, 1))
    ok &= check("PD: Column holds Row down by playing D",
                approx(rg.minimax_row(pd).punisher_mix, [0, 1]))
    ok &= check("PD: Row holds Column down by playing D",
                approx(rg.minimax_col(pd).punisher_mix, [0, 1]))
    ok &= check("CHECK Matching Pennies: both minimax values are 0",
                approx(rg.minimax_row(mp).value, 0) and approx(rg.minimax_col(mp).value, 0))
    ok &= check("CHECK Matching Pennies: holding the other player to 0 takes a 50/50 mixture",
                approx(rg.minimax_row(mp).punisher_mix, [.5, .5])
                and approx(rg.minimax_col(mp).punisher_mix, [.5, .5]))
    ok &= check("describe_mix: pure strategy by name",
                rg.describe_mix(("C", "D"), np.array([0.0, 1.0])) == "D")
    ok &= check("describe_mix: a mixture in whole percents",
                rg.describe_mix(("Heads", "Tails"), np.array([.5, .5])) == "Heads 50%, Tails 50%")
    ok &= check("describe_mix: drops zero entries, keeps a needed decimal",
                rg.describe_mix(("a", "b", "c"), np.array([1 / 3, 0, 2 / 3])) == "a 33.3%, c 66.7%")

    rng = np.random.default_rng(2026)
    agree = True
    for _ in range(200):
        g = _random_game(rng)
        agree &= approx(rg.minimax_row(g).value, _maxmin(g.A), 1e-7)
        agree &= approx(rg.minimax_col(g).value, _maxmin(g.B.T), 1e-7)
    ok &= check("minimax equals the separately solved maxmin on 200 seeded random games", agree)
    return ok


def main():
    ok = True
    ok &= model_checks()
    ok &= minimax_checks()
    print("\n" + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
