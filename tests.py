"""
tests.py: correctness checks for the repeated-game analyzer.

Each check compares the model with a result you can derive by hand or get from
an independent source. Run `python tests.py`; every line should start [PASS].
The Pages deploy runs this file and stops on a failure, so a wrong number never
reaches students. Lines starting "CHECK" are Prof. Smead's checks for Project 5.

Random games are drawn from fixed seeds, so every run is identical.
"""
import sys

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
PHONE_CHART_WIDTH = 340   # px: how wide the phone chart shows on a 390px-wide phone (measured)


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
    try:
        rg.make_game([[1, 1e15], [0, 1]], [[0, 0], [0, 0]])
        why = ""
    except ValueError as exc:
        why = str(exc)
    ok &= check("make_game refuses a payoff beyond a trillion with a plain message",
                why == "Row's payoffs: keep every payoff between −1,000,000,000,000 and 1,000,000,000,000.")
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
    ok &= check("describe_mix: a real but tiny weight says under 0.1% / over 99.9%, not 0.0% / 100.0%",
                rg.describe_mix(("Row 1", "Row 2"), np.array([1 - 5e-7, 5e-7]))
                == "Row 1 over 99.9%, Row 2 under 0.1%"
                and rg.describe_mix(("a", "b", "c"), np.array([.5, .5 - 5e-9, 5e-9]))
                == "a 50%, b 50%, c under 0.1%")

    rng = np.random.default_rng(2026)
    agree = True
    for _ in range(200):
        g = _random_game(rng)
        agree &= approx(rg.minimax_row(g).value, _maxmin(g.A), 1e-7)
        agree &= approx(rg.minimax_col(g).value, _maxmin(g.B.T), 1e-7)
    ok &= check("minimax equals the separately solved maxmin on 200 seeded random games", agree)
    return ok


def _best_response_ok(A, B, p, q, tol=1e-7):
    """Independent equilibrium test: no pure strategy beats the mixture."""
    return (A @ q).max() <= p @ A @ q + tol and (p @ B).max() <= p @ B @ q + tol


def _eq_key(p, q):
    return tuple(np.round(np.r_[p, q], 6))


STAG_HUNT = rg.make_game([[4, 0], [3, 3]], [[4, 3], [0, 3]], ("Stag", "Hare"), ("Stag", "Hare"))
# Row strictly prefers row 1; Column is then indifferent: a whole line of equilibria.
DEGENERATE = rg.make_game([[1, 1], [0, 0]], [[1, 1], [0, 0]])


def nash_checks():
    ok = True
    e = rg.nash_equilibria(PD)
    ok &= check("PD: the only one-shot equilibrium is (D, D), paying (1, 1)",
                len(e) == 1 and e[0].pure and approx([e[0].u1, e[0].u2], [1, 1])
                and approx(e[0].p, [0, 1]) and approx(e[0].q, [0, 1]))
    e = rg.nash_equilibria(MP)
    ok &= check("Matching Pennies: one mixed equilibrium, 50/50 each, paying (0, 0)",
                len(e) == 1 and not e[0].pure and approx(e[0].p, [.5, .5])
                and approx(e[0].q, [.5, .5]) and approx([e[0].u1, e[0].u2], [0, 0]))
    e = rg.nash_equilibria(STAG_HUNT)
    ok &= check("Stag Hunt: two pure equilibria listed first, then the mixed one (3/4 Stag)",
                len(e) == 3 and e[0].pure and e[1].pure and not e[2].pure
                and approx(e[0].p, [1, 0]) and approx(e[1].p, [0, 1])
                and approx(e[2].p, [.75, .25]) and approx(e[2].q, [.75, .25]))
    e = rg.nash_equilibria(DEGENERATE)
    ok &= check("degenerate game: the two extreme equilibria (Row 1, Col 1), (Row 1, Col 2)",
                len(e) == 2 and all(x.pure for x in e)
                and {_eq_key(x.p, x.q) for x in e} == {_eq_key([1, 0], [1, 0]), _eq_key([1, 0], [0, 1])})
    ok &= check("degenerate game: the continuum is flagged", rg.has_continuum(DEGENERATE, e))
    ok &= check("PD, Matching Pennies and Stag Hunt are not flagged",
                not any(rg.has_continuum(g, rg.nash_equilibria(g)) for g in (PD, MP, STAG_HUNT)))
    # pure coordination: the mixed equilibrium sits exactly halfway between the
    # two pure ones, so a naive midpoint test would wrongly report a continuum
    coord = rg.make_game([[1, 0], [0, 1]], [[1, 0], [0, 1]])
    ok &= check("pure coordination: 3 isolated equilibria, not flagged as a continuum",
                len(rg.nash_equilibria(coord)) == 3
                and not rg.has_continuum(coord, rg.nash_equilibria(coord)))
    ok &= check("is_nash: (D, D) yes, (C, C) no",
                rg.is_nash(PD, np.array([0., 1.]), np.array([0., 1.]))
                and not rg.is_nash(PD, np.array([1., 0.]), np.array([1., 0.])))
    ok &= check("describe_eq: pure", rg.describe_eq(PD, rg.nash_equilibria(PD)[0]) == "(D, D)")
    ok &= check("describe_eq: mixed",
                rg.describe_eq(MP, rg.nash_equilibria(MP)[0])
                == "Row: Heads 50%, Tails 50% · Column: Heads 50%, Tails 50%")

    import nashpy
    rng = np.random.default_rng(7)
    all_br, all_match = True, True
    for _ in range(150):
        g = _random_game(rng, -10, 10, integer=False)
        mine = rg.nash_equilibria(g)
        all_br &= all(_best_response_ok(g.A, g.B, x.p, x.q) for x in mine)
        theirs = {_eq_key(p, q) for p, q in nashpy.Game(g.A, g.B).vertex_enumeration()}
        all_match &= {_eq_key(x.p, x.q) for x in mine} == theirs
    ok &= check("150 seeded random games: every equilibrium passes a best-response test", all_br)
    ok &= check("150 seeded random games: same equilibria as nashpy's vertex enumeration", all_match)
    return ok


def _holds(g, i, j, e, delta, tol=1e-9):
    """The definition, written out: on cell (i, j), no switch to another action
    pays, when switching earns its one-shot payoff today and then the threat e
    forever. (Average payoffs: (1 - delta) * today + delta * the future.)"""
    m, n = g.shape
    for k in range(m):
        if k != i and (1 - delta) * g.A[k, j] + delta * e.u1 > g.A[i, j] + tol:
            return False
    for l in range(n):
        if l != j and (1 - delta) * g.B[i, l] + delta * e.u2 > g.B[i, j] + tol:
            return False
    return True


def _sustained_by_definition(g, i, j, eqs, delta):
    """Some one-shot equilibrium works as the threat at this delta."""
    return any(_holds(g, i, j, e, delta) for e in eqs)


# Row gains by switching from (0, 0) unless delta >= 1/2; Column doesn't gain,
# but Column likes the only equilibrium (1, 1) better than the cell (5 > 2), so
# above delta = 1/4 Column switches on purpose to set it off. The two ranges
# don't overlap, so cell (0, 0) can't be sustained at any delta.
PREFERS_THREAT = rg.make_game([[2, 0], [3, 1]], [[2, 1], [0, 5]])

# Smead's example (email 2026-12-09): cell (0, 0) holds only in a band,
# 1/2 <= delta <= 2/3. Column needs delta >= 1/2 not to switch to 3; Row likes
# the only equilibrium (1, 1), which pays Row 3, better than the cell's 2, so
# above 2/3 Row deviates on purpose to set the threat off.
BAND_GAME = rg.make_game([[2, 0], [0, 3]], [[2, 3], [0, 1]])


def sustain_checks():
    ok = True
    a = rg.analyze(PD)
    cc = a.sustain[(0, 0)]
    ok &= check("CHECK PD: cooperation is sustained exactly when delta >= 1/2",
                approx(cc.delta, .5) and rg.sustainable(cc, 0.50) and not rg.sustainable(cc, 0.49))
    ok &= check("PD: the threat is going back to (D, D) forever",
                cc.threat is not None and cc.threat.pure and approx([cc.threat.u1, cc.threat.u2], [1, 1]))
    ok &= check("PD: (D, D) is itself a one-shot equilibrium, so it needs delta 0",
                a.sustain[(1, 1)].delta == 0)
    ok &= check("PD: (C, D) and (D, C) can't be sustained by going back to (D, D)",
                a.sustain[(0, 1)].delta is None and a.sustain[(1, 0)].delta is None)
    ok &= check("PD: analysis carries the minimax values and equilibria",
                approx(a.mm_row.value, 1) and approx(a.mm_col.value, 1)
                and len(a.equilibria) == 1 and not a.continuum and a.feasible.kind == "polygon")
    ok &= check("Matching Pennies: no cell can be sustained this way",
                all(s.delta is None for s in rg.analyze(MP).sustain.values()))
    sh = rg.analyze(STAG_HUNT).sustain
    ok &= check("Stag Hunt: both pure equilibria need delta 0, (Stag, Hare) can't be sustained",
                sh[(0, 0)].delta == 0 and sh[(1, 1)].delta == 0 and sh[(0, 1)].delta is None)
    dg = rg.analyze(DEGENERATE)
    ok &= check("degenerate game: both equilibrium cells need delta 0, continuum flagged",
                dg.sustain[(0, 0)].delta == 0 and dg.sustain[(0, 1)].delta == 0 and dg.continuum)
    big = rg.analyze(rg.make_game(2e11 * PD.A, 2e11 * PD.B))   # largest payoff 1e12, the cap
    ok &= check("payoffs up to the cap (the PD x 2e11): (C, C) still needs delta 1/2, minimax values 2e11",
                approx(big.sustain[(0, 0)].delta, .5) and approx(big.mm_row.value / 2e11, 1)
                and approx(big.mm_col.value / 2e11, 1) and big.feasible.kind == "polygon")
    tiny = rg.analyze(rg.make_game(1e-10 * PD.A, 1e-10 * PD.B))
    ok &= check("tiny payoffs (the PD x 1e-10): (C, C) still needs delta 1/2, the feasible set is a polygon, "
                "minimax values 1e-10",
                tiny.sustain[(0, 0)].delta is not None and approx(tiny.sustain[(0, 0)].delta, .5)
                and tiny.feasible.kind == "polygon" and len(tiny.feasible.vertices) == 4
                and approx(tiny.mm_row.value / 1e-10, 1) and approx(tiny.mm_col.value / 1e-10, 1)
                and len(tiny.equilibria) == 1 and not tiny.continuum)
    pt = rg.analyze(PREFERS_THREAT).sustain
    ok &= check("a threat the other player likes better than the cell: here its range and Row's "
                "don't overlap, so never sustained",
                pt[(0, 0)].delta is None and pt[(1, 1)].delta == 0)
    bg = rg.analyze(BAND_GAME).sustain[(0, 0)]
    ok &= check("CHECK Smead's band game: cell (0, 0) is sustained exactly for 1/2 <= delta <= 2/3",
                bg.delta is not None and approx(bg.delta, .5) and rg.capped(bg)
                and len(bg.bands) == 1 and approx(bg.bands[0][1], 2 / 3)
                and all(rg.sustainable(bg, d) for d in (.5, .55, .6, .66, 2 / 3))
                and not any(rg.sustainable(bg, d) for d in (0, .49, .67, .8, .99)))
    ok &= check("Smead's band game: readout text '1/2 (0.50) to 2/3 (0.667)'",
                rg.band_text(bg) == "1/2 (0.50) to 2/3 (0.667)")
    pd_cc = rg.analyze(PD).sustain[(0, 0)]
    ok &= check("PD: (C, C) is not capped (sustained for every delta from 1/2 up)",
                not rg.capped(pd_cc) and rg.band_text(pd_cc) == "from 1/2 (0.50) up")
    ok &= check("format_delta_upper rounds down: 2/3 (0.667), 3/4 (0.75), 0.3719 as 0.37, 1/3 (0.33), 0.3786 as 0.378",
                rg.format_delta_upper(2 / 3) == "2/3 (0.667)" and rg.format_delta_upper(.75) == "3/4 (0.75)"
                and rg.format_delta_upper(0.3719) == "0.37" and rg.format_delta_upper(1 / 3) == "1/3 (0.33)"
                and rg.format_delta_upper(0.3786) == "0.378")
    ok &= check("format_delta: 0, 1/2 (0.50), 2/3 (0.67), 1/3 (0.333), 0.504, 0.3713 as 0.372, 0.996",
                rg.format_delta(0) == "0" and rg.format_delta(.5) == "1/2 (0.50)"
                and rg.format_delta(2 / 3) == "2/3 (0.67)" and rg.format_delta(1 / 3) == "1/3 (0.333)"
                and rg.format_delta(0.504) == "0.504" and rg.format_delta(0.3713) == "0.372"
                and rg.format_delta(0.996) == "0.996")
    ok &= check("nice_fraction", rg.nice_fraction(.25) == "1/4" and rg.nice_fraction(0.3713) is None)

    # The δ shown must agree with the slider: at every stop 0.00, 0.01, ..., 0.99
    # the readout says Sustained exactly when the stop is at least the decimal shown.
    def shown(x):
        return float(rg.format_delta(x).split("(")[-1].rstrip(")"))
    rng = np.random.default_rng(13)
    values = ([float(v) for v in rng.uniform(0, 1, 2000)]
              + [k / d for d in range(2, 13) for k in range(1, d)]
              + [0.504, 0.5004, 0.996, 0.9995]
              + [s / 100 + e for s in range(1, 100) for e in (-1e-7, 1e-7)])
    stops = [round(k / 100, 2) for k in range(100)]
    wrong = []
    for x in values:
        v = shown(x)
        if any(rg.sustainable(rg.Sustain(x, None), s) != (s >= v - 1e-9) for s in stops):
            wrong.append(x)
    ok &= check(f"the δ shown agrees with the slider at every stop 0.00-0.99: {len(values)} values "
                "(2000 seeded random, every k/d with d <= 12, 0.504, 0.5004, 0.996, 0.9995, "
                "each stop ± 1e-7)", not wrong)
    for x in wrong[:6]:
        print(f"       {x!r} shows as {rg.format_delta(x)}")

    # The same for the top of a band: at every stop the cell is sustained
    # (below the top) exactly when the stop is at most the decimal shown.
    def shown_upper(x):
        return float(rg.format_delta_upper(x).split("(")[-1].rstrip(")"))
    wrong = [x for x in values
             if any(rg.sustainable(rg.Sustain(0.0, None, ((0.0, x, None),)), s) != (s <= shown_upper(x) + 1e-9)
                    for s in stops)]
    ok &= check(f"the top of a band shown agrees with the slider at every stop: {len(values)} values", not wrong)
    for x in wrong[:6]:
        print(f"       {x!r} shows as {rg.format_delta_upper(x)}")

    # scale and sign (Review Focus 3): A -> 1e4*A - 500, or A -> 1e-10*A, changes nothing
    rng = np.random.default_rng(11)
    games = [PD, STAG_HUNT] + [_random_game(rng) for _ in range(50)]
    same = True
    for g in games:
        a1 = rg.analyze(g)
        for k, shift in ((1e4, -500), (1e-10, 0)):
            h = rg.make_game(k * g.A + shift, k * g.B + shift)
            a2 = rg.analyze(h)
            same &= [_eq_key(x.p, x.q) for x in a1.equilibria] == [_eq_key(x.p, x.q) for x in a2.equilibria]
            same &= a1.feasible.kind == a2.feasible.kind and a1.continuum == a2.continuum
            for cell in a1.sustain:
                d1, d2 = a1.sustain[cell].delta, a2.sustain[cell].delta
                same &= (d1 is None and d2 is None) or (d1 is not None and d2 is not None and approx(d1, d2, 1e-7))
    ok &= check("rescaling and shifting payoffs (x1e4 - 500, and x1e-10) leaves equilibria, the feasible set's "
                "shape and every delta unchanged", same)

    # a huge common offset (Smead's PD + 1e9 / + 1e10 case): tolerances follow the
    # payoff spread, not the payoff size, so nothing changes
    rng = np.random.default_rng(17)
    games = [PD, STAG_HUNT, MP, BAND_GAME] + [_random_game(rng) for _ in range(40)]
    same = True
    for g in games:
        a1 = rg.analyze(g)
        for off in (1e9, 1e10):
            a2 = rg.analyze(rg.make_game(g.A + off, g.B + off))
            same &= [_eq_key(x.p, x.q) for x in a1.equilibria] == [_eq_key(x.p, x.q) for x in a2.equilibria]
            same &= (a1.feasible.kind == a2.feasible.kind
                     and len(a1.feasible.vertices) == len(a2.feasible.vertices)
                     and a1.continuum == a2.continuum
                     and approx(a1.mm_row.value, a2.mm_row.value - off, 1e-6)
                     and approx(a1.mm_col.value, a2.mm_col.value - off, 1e-6))
            for cell in a1.sustain:
                s1, s2 = a1.sustain[cell], a2.sustain[cell]
                same &= (s1.delta is None) == (s2.delta is None) and len(s1.bands) == len(s2.bands)
                same &= all(approx([l1, h1], [l2, h2], 1e-6)
                            for (l1, h1, _), (l2, h2, _) in zip(s1.bands, s2.bands))
    ok &= check("adding 1e9 or 1e10 to every payoff (PD, Stag Hunt, Matching Pennies, the band game, 40 random) "
                "changes no equilibrium, feasible-set shape, minimax value or delta band", same)

    # the definition, on seeded random games: at every delta checked, the app says
    # "sustained" exactly when some one-shot equilibrium works as the threat. The
    # deltas checked are 0, 0.001, ..., 0.999 plus each band's ends and points just
    # outside them, so a band that should stop below 1 can't slip through.
    rng = np.random.default_rng(5)
    defn, cells, capped_cells, bad = True, 0, 0, []
    grid = [k / 1000 for k in range(1000)]
    for _ in range(300):
        g = _random_game(rng)
        an = rg.analyze(g)
        for (i, j), s in an.sustain.items():
            cells += 1
            capped_cells += rg.capped(s)
            ends = [x for lo, hi, _ in s.bands for x in (lo, hi, lo - 1e-4, hi + 1e-4) if 0 <= x < 1]
            for d in grid + ends:
                if rg.sustainable(s, d) != _sustained_by_definition(g, i, j, an.equilibria, d):
                    defn = False
                    bad.append((g, (i, j), d))
                    break
            if s.delta is not None:                  # delta is the smallest delta that works
                defn &= _sustained_by_definition(g, i, j, an.equilibria, s.delta)
                if s.delta > 1e-3:
                    defn &= not _sustained_by_definition(g, i, j, an.equilibria, s.delta - 1e-3)
    ok &= check(f"300 seeded random games ({cells} cells, {capped_cells} only in a band): sustained "
                "exactly where the definition says, at 1000+ deltas each", defn)
    for g, cell, d in bad[:3]:
        print(f"       A={g.A.tolist()} B={g.B.tolist()} cell {cell} at delta {d}")

    try:                                     # optional cross-check, test-only package
        import quantecon as qe
    except Exception as exc:                 # noqa: BLE001 (any import failure means skip)
        print(f"[NOTE] quantecon not available ({type(exc).__name__}); its cross-check is skipped")
    else:
        from scipy.spatial import Delaunay

        def in_set(delta, point):
            stage = qe.game_theory.NormalFormGame(np.dstack([PD.A, PD.B]))
            hull = qe.game_theory.RepeatedGame(stage, delta).equilibrium_payoffs()
            return Delaunay(hull.points[hull.vertices]).find_simplex(point) >= 0
        ok &= check("quantecon: (3, 3) is an equilibrium payoff of the repeated PD at delta 0.6, not at 0.4",
                    in_set(0.6, [3, 3]) and not in_set(0.4, [3, 3]))
    return ok


def entry_checks():
    """Reading the payoff boxes (Review Focus 1: blank or non-numeric entries)."""
    ok = True
    names = ("C", "D")
    A, B = rg.read_payoffs([["3", "0"], ["5", "1"]], [["3", "5"], ["0", "1"]], names, names)
    ok &= check("payoff boxes read into the two tables",
                approx(A, PD.A) and approx(B, PD.B) and A.dtype == float)
    A, B = rg.read_payoffs([[" 1.5 ", "−2"], ["0", "4"]], [["1", "1"], ["1", "1"]], names, names)
    ok &= check("spaces are ignored and a typed minus sign (−) works", approx(A, [[1.5, -2], [0, 4]]))

    def message(rows, cols):
        try:
            rg.read_payoffs(rows, cols, names, names)
        except ValueError as exc:
            return str(exc)
        return ""
    full = [["1", "1"], ["1", "1"]]
    m = message([["1", ""], ["1", "1"]], full)
    ok &= check("an empty box names the player and the cell", "Row's payoff in (C, D)" in m and "empty" in m)
    m = message(full, [["1", "1"], [None, "1"]])
    ok &= check("a missing value counts as empty", "Column's payoff in (D, C)" in m and "empty" in m)
    m = message(full, [["1", "1"], ["1", "   "]])
    ok &= check("a box of spaces counts as empty", "Column's payoff in (D, D)" in m and "empty" in m)
    m = message([["1", "1"], ["abc", "1"]], full)
    ok &= check("a non-number names the cell and what was typed",
                "Row's payoff in (D, C)" in m and "abc" in m and "number" in m)
    ok &= check("infinity and NaN are refused",
                "ordinary number" in message([["inf", "1"], ["1", "1"]], full)
                and "ordinary number" in message(full, [["1", "nan"], ["1", "1"]]))
    ok &= check("a payoff beyond a trillion is refused, naming the cell and the range",
                message([["1", "1e15"], ["1", "1"]], full)
                == "Row's payoff in (C, D) is too big. "
                   "Keep payoffs between −1,000,000,000,000 and 1,000,000,000,000."
                and "Column's payoff in (D, D) is too big" in message(full, [["1", "1"], ["1", "-1e15"]]))
    ok &= check("a payoff of exactly a trillion either way is accepted",
                message([["1e12", "-1000000000000"], ["1", "1"]], full) == "")

    # The form starts each box with payoff_text(x); pressing Apply again must
    # read back exactly the same game (so it keeps its payoffs and its name).
    def round_trip(g):
        m, n = g.shape
        A, B = rg.read_payoffs([[rg.payoff_text(g.A[i, j]) for j in range(n)] for i in range(m)],
                               [[rg.payoff_text(g.B[i, j]) for j in range(n)] for i in range(m)],
                               g.row_names, g.col_names)
        return np.array_equal(A, g.A) and np.array_equal(B, g.B)
    odd = rg.make_game([[12345678901, 0.1], [999999999999.5, -1.5e-7]], [[1 / 3, -0.0], [2.675, 2**39 + 1]])
    rng = np.random.default_rng(11)
    floats = [rg.make_game(rng.normal(0, 1e3, (4, 4)), rng.normal(0, 1e-3, (4, 4))) for _ in range(20)]
    ok &= check("payoff boxes round-trip exactly: the examples, 12345678901, 999999999999.5, 2^39 + 1, 1/3, "
                "1.5e-7, 20 random float games",
                all(round_trip(g) for g in [PD, MP, odd] + floats))
    ok &= check("payoff box text is plain: 3, 2.5, 0.1, -1, 12345678901 (no '.0', no rounding)",
                [rg.payoff_text(v) for v in (3.0, 2.5, 0.1, -1, 12345678901)]
                == ["3", "2.5", "0.1", "-1", "12345678901"])
    ok &= check("numbers print as 3, 2.5, −1.33, 3,000,000 and a tiny negative as 0",
                [rg.format_number(v) for v in (3.0, 2.5, -4 / 3, 3e6, -0.001, -2)]
                == ["3", "2.5", "−1.33", "3,000,000", "0", "−2"])
    return ok


def plot_checks():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors
    import matplotlib.figure
    import matplotlib.text
    import matplotlib.pyplot as plt
    import plots
    ok = True
    zeros3 = rg.resize(rg.make_game([[0, 0], [0, 0]], [[0, 0], [0, 0]]), 3, 3)
    flat = rg.make_game([[2, 2], [2, 2]], [[2, 2], [2, 2]])
    for name, g in [("PD", PD), ("Matching Pennies", MP), ("all-equal", flat), ("3x3 zeros", zeros3)]:
        fig = plots.payoff_chart(rg.analyze(g), 0.6, (0, 0))
        ok &= check(f"chart draws: {name}", isinstance(fig, matplotlib.figure.Figure))
        plt.close(fig)
    ok &= check("coincident points get one merged label", len(plots.label_groups(rg.analyze(zeros3))) == 1)
    ok &= check("more than 3 cells on one spot are counted, not listed",
                plots.label_groups(rg.analyze(zeros3))[0][2] == "9 cells")
    groups = plots.label_groups(rg.analyze(rg.make_game([[1, 0], [0, 1]], [[1, 0], [0, 1]], ("a", "b"), ("x", "y"))))
    ok &= check("2 or 3 cells on one spot are listed together",
                len(groups) == 2 and any(t == "(a, y), (b, x)" for _, _, t in groups))
    ok &= check("PD: four separate labels", len(plots.label_groups(rg.analyze(PD))) == 4)
    rng = np.random.default_rng(3)
    drew = True
    for _ in range(30):
        m, n = 4, 4
        g = rg.make_game(rng.integers(-9, 10, (m, n)), rng.integers(-9, 10, (m, n)))
        fig = plots.payoff_chart(rg.analyze(g), float(rng.uniform(0, 0.99)), (int(rng.integers(m)), int(rng.integers(n))))
        drew &= isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)
    ok &= check("30 seeded random 4x4 games draw", drew)

    def legend_columns(fig):
        fig.canvas.draw()
        return len({round(t.get_window_extent().x0) for t in fig.legends[0].get_texts()})
    full = plots.payoff_chart(rg.analyze(PD), 0.6, (0, 0))
    phone = plots.payoff_chart(rg.analyze(PD), 0.6, (0, 0), compact=True)
    ok &= check("phone chart: narrower than the full chart, legend in 2 columns (full chart: 3)",
                phone.get_figwidth() < full.get_figwidth() and legend_columns(phone) == 2
                and legend_columns(full) == 3)
    plt.close(full)
    plt.close(phone)

    def smallest_text_px(fig, shown_width):
        """The smallest text on the chart, in screen pixels, when the picture
        is shown shown_width pixels wide."""
        sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text)
                 if t.get_visible() and t.get_text().strip()]
        return min(sizes) * fig.dpi / 72 * shown_width / (fig.get_figwidth() * fig.dpi)
    w5 = rg.make_game([[3, 0, -1, 2], [5, 1, 4, 0], [-1, 2, 1, 3], [0, -2, 2.5, 1]],
                      [[3, 5, 2, -1], [0, 1, -2, 3], [4, 2, 1, 0], [0, 6, 1.5, -1]])
    small = []
    for g in (PD, w5):
        fig = plots.payoff_chart(rg.analyze(g), 0.6, (0, 0), compact=True)
        small.append(smallest_text_px(fig, PHONE_CHART_WIDTH))
        plt.close(fig)
    ok &= check(f"phone chart: no text under 10px when shown {PHONE_CHART_WIDTH}px wide, as on a "
                f"390px phone (smallest: {min(small):.1f}px)", min(small) >= 10)

    # Label placement. crowding() lists every label or minimax tag that covers
    # a mark, is crossed by a minimax line or overlaps another text, and every
    # leader line that runs over a mark or a text.
    problems, missing = [], []
    for name, g, cells in [("PD", PD, [(i, j) for i in range(2) for j in range(2)]),
                           ("Matching Pennies", MP, [(i, j) for i in range(2) for j in range(2)]),
                           ("4x4", w5, [(0, 0), (1, 1), (2, 0), (3, 3)])]:
        an = rg.analyze(g)
        for cell in cells:
            for compact in (False, True):
                fig = plots.payoff_chart(an, 0.6, cell, compact=compact)
                problems += [f"{name} {cell} {'phone' if compact else 'full'}: {p}"
                             for p in plots.crowding(fig)]
                if not compact or g is not w5:
                    missing += [f"{name} {cell}: {t}" for t in plots.left_off(fig)]
                plt.close(fig)
    ok &= check("labels and minimax tags stay clear of the marks, the lines and each other: "
                "PD, Matching Pennies and a 4x4 game, every chart full and phone", not problems)
    for p in problems[:6]:
        print("      ", p)
    ok &= check("every point is labelled: PD and Matching Pennies full and phone, the 4x4 game full",
                not missing)
    for p in missing[:6]:
        print("      ", p)

    drew, chosen_drawn = True, True
    for g in [MP, zeros3] + [rg.make_game(rng.integers(-9, 10, (4, 4)), rng.integers(-9, 10, (4, 4)))
                             for _ in range(10)]:
        m, n = g.shape
        cell = (int(rng.integers(m)), int(rng.integers(n)))
        an = rg.analyze(g)
        fig = plots.payoff_chart(an, float(rng.uniform(0, 0.99)), cell, compact=True)
        drew &= isinstance(fig, matplotlib.figure.Figure)
        # (the phone chart lists cells that share a spot one per line)
        mine = [t.replace(", (", "\n(") for x, y, t in plots.label_groups(an)
                if (x, y) == (g.A[cell], g.B[cell])]
        chosen_drawn &= len(mine) == 1 and mine[0] not in plots.left_off(fig)
        plt.close(fig)
    ok &= check("phone chart draws: Matching Pennies, 3x3 zeros, 10 seeded random 4x4 games", drew)
    ok &= check("a crowded chart may leave a label off, but never the chosen cell's: the same 12 games",
                chosen_drawn)

    # Cells on one spot share a dot, filled if any of them is sustained; but
    # the chosen cell's dot shows the chosen cell's own status, so the ring
    # never sits on a blue dot while the readout says "Not sustained".
    def filled(fig):
        return {(float(x), float(y)) for line in fig.axes[0].get_lines()
                if line.get_marker() == "o"
                and matplotlib.colors.same_color(line.get_markerfacecolor(), plots.SUSTAINED)
                for x, y in zip(line.get_xdata(), line.get_ydata())}
    pd3 = rg.analyze(rg.resize(PD, 3, 3))   # five cells at (0, 0); only (Row 3, Col 3) is sustained
    agree, shared = True, {}
    for cell in pd3.sustain:
        fig = plots.payoff_chart(pd3, 0.6, cell)
        dots = filled(fig)
        plt.close(fig)
        point = (float(pd3.game.A[cell]), float(pd3.game.B[cell]))
        agree &= (point in dots) == rg.sustainable(pd3.sustain[cell], 0.6)
        shared[cell] = (0.0, 0.0) in dots
    ok &= check("the chosen cell's dot is filled exactly when the chosen cell is sustained: "
                "every cell of the PD resized to 3x3",
                agree and not shared[(0, 2)] and shared[(2, 2)] and shared[(0, 0)])
    big = rg.make_game(1e6 * PD.A, -1e6 * PD.B)
    fig = plots.payoff_chart(rg.analyze(big), 0.6, (0, 0))
    ok &= check("huge and negative payoffs draw", isinstance(fig, matplotlib.figure.Figure))
    plt.close(fig)
    return ok


def main():
    if hasattr(sys.stdout, "reconfigure"):   # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ok = True
    ok &= model_checks()
    ok &= minimax_checks()
    ok &= nash_checks()
    ok &= sustain_checks()
    ok &= entry_checks()
    ok &= plot_checks()
    print("\n" + ("ALL TESTS PASSED" if ok else "SOME TESTS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
