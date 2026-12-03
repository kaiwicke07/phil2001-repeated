# Repeated-Game Analyzer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A browser app (marimo, hosted on GitHub Pages) that does Smead's Project 5 "Start" list for any two-player game and passes his "Check" in automated tests.

**Architecture:** Mirrors Smead's course tools: a pure-math module (`repeated.py`), a drawing module (`plots.py`, matplotlib only), a thin marimo app (`app.py`) that wires controls to them, and a plain `tests.py` that prints `[PASS]/[FAIL]` lines. A separate `check_browser.py` exports the WASM page and loads it in headless Chrome before anything is pushed.

**Tech Stack:** Python 3.12, numpy, scipy (`linprog`, `ConvexHull`), matplotlib, marimo (`export html-wasm`); tests also use nashpy, quantecon (optional), playwright (system Chrome).

**Spec:** `docs/superpowers/specs/2026-12-03-repeated-game-analyzer-design.md` (read it first; this plan argues from it).

**Reference code (read-only):** Smead's `rorysmead/phil2001-replicator` (clone with `git clone --depth 1 https://github.com/rorysmead/phil2001-replicator.git` into a scratch folder). Copy its patterns for the app's module-loader cell, the payoff form, `tests.py` style and `deploy.yml`.

## Global Constraints

- Scope is Smead's "Start" list only. No "Later" items, no presets beyond the two check games, no notebook/CITATION/CONTRIBUTING/NOTES.
- App imports only numpy, scipy, matplotlib, marimo (they load in Pyodide). nashpy, quantecon, playwright appear only in tests/scripts.
- Browser-build rules: the deploy copies `repeated.py` and `plots.py` next to `index.html`; `app.py` fetches them via the absolute `mo.notebook_location()` URL, loads them with `importlib`, and imports `matplotlib` and `scipy` directly so marimo's loader installs them (copy Smead's loader cell).
- Payoff entry is one form submitted by an "Apply payoffs" button.
- `tests.py`: run as `python tests.py`, one `[PASS] name` / `[FAIL] name` line per check, ends with `ALL TESTS PASSED` or `SOME TESTS FAILED`, exit code 0/1. Any randomness uses `np.random.default_rng(seed)` with a fixed seed.
- Game sizes: 2 to 4 strategies per player. δ slider 0 to 0.99, step 0.01. Sustained exactly when δ ≥ δ* (weak inequality, with a small tolerance).
- Examples (exactly two): `"Prisoner's Dilemma"` with strategies `C`, `D`, A = [[3, 0], [5, 1]], B = [[3, 5], [0, 1]]; `"Matching Pennies"` with `Heads`, `Tails`, A = [[1, -1], [-1, 1]], B = [[-1, 1], [1, -1]]. App opens on the PD.
- Typed-in games name strategies `Row 1…Row m` and `Col 1…Col n`; no name editing.
- Disclosure: one readme line, "Built with Claude Code." License MIT, "Copyright (c) 2026 Kai Wicke".
- Look: designed, not generic AI. Banned: dark background with one neon accent, gradient cards, glassy panels, emoji, small uppercase monospace labels, 01/02/03 numbering, decorative icons, marketing copy.
- Commits: no `Co-Authored-By` or "Generated with" lines. Creating the GitHub repo, pushing and enabling Pages wait for Kai's explicit OK.
- Commands below are Git Bash on Windows, run from `C:\Users\kaiwi\phil2001-repeated`; the venv Python is `.venv/Scripts/python`.

## Review Focus

1. **Blank or non-numeric payoff entries:** the app shows a plain message and keeps showing the last good game; nothing crashes. (Test in Task 1: `make_game` rejects NaN/inf/None with `ValueError`; browser check in Task 6.)
2. **Coincident payoff points** (e.g. the zeros that appear after enlarging a game): one merged label per location, feasible set drawn as a point or segment, no crash. (Test in Task 5.)
3. **Payoff scale and sign** (huge, tiny, negative numbers): same equilibria mixtures and same δ* after `A → 1e4·A − 500` (and the same for B). (Test in Task 4.)
4. **Ties and degenerate games** (a continuum of equilibria): extreme equilibria listed, the continuum flagged, δ* still correct. (Tests in Tasks 3 and 4.)
5. **Resizing after editing:** kept cells keep their payoffs, new cells are 0, the chosen cell falls back to the top-left cell if it no longer exists. (Test in Task 1 for `resize`; browser check in Task 6.)

---

### Task 1: Repo, game model, feasible set

**Files:**
- Create: `.gitignore` (`.venv/`, `build/`, `__pycache__/`, `__marimo__/`), `LICENSE` (MIT, Kai Wicke), `requirements-dev.txt` (`marimo`, `numpy`, `scipy`, `matplotlib`, `nashpy`, `playwright`, `uv`), `repeated.py`, `tests.py`

**Interfaces:**
- Produces (in `repeated.py`):
  - `@dataclass(frozen=True) class Game: A: np.ndarray; B: np.ndarray; row_names: tuple[str, ...]; col_names: tuple[str, ...]; name: str = ""`
  - `make_game(A, B, row_names=None, col_names=None, name="") -> Game`: converts to float arrays; raises `ValueError` (plain-English message) if shapes differ, a dimension is outside 2..4, or any entry is None/NaN/inf; default names `Row 1…`, `Col 1…`.
  - `EXAMPLES: dict[str, Game]` with the two games in Global Constraints, in that order.
  - `cell_label(g: Game, i: int, j: int) -> str` → `"(C, D)"`
  - `resize(g: Game, m: int, n: int) -> Game`: keeps `A[:m', :n']`, zeros elsewhere; names: kept ones stay, new ones are `Row k`/`Col k`; `name=""`.
  - `@dataclass(frozen=True) class FeasibleSet: kind: str  # "point" | "segment" | "polygon"; vertices: np.ndarray  # (k, 2)`
  - `feasible_set(g: Game) -> FeasibleSet`
- Produces (in `tests.py`): `check(name, cond) -> bool`, `approx(a, b, tol=1e-6) -> bool`, `main() -> int`, the PASS/FAIL harness from Global Constraints.

- [ ] **Step 1: Set up the environment and repo**

Kai's rule: tools install **only inside the project folder** (deleting the folder removes them). So: a plain venv from the installed Python (3.14), no `--user` installs, no pip cache, playwright uses the system Chrome (no browser download). The deploy still tests on 3.12.

```bash
cd /c/Users/kaiwi/phil2001-repeated && git init -b main
python -m venv .venv
.venv/Scripts/python -m pip install --no-cache-dir -r requirements-dev.txt
.venv/Scripts/python -c "import marimo, numpy, scipy, matplotlib, nashpy; print('ok', marimo.__version__)"
```
Expected: `ok <version>`. (Write `requirements-dev.txt` first.) If a package has no 3.14 wheel, drop it to optional and note it.

- [ ] **Step 2: Write the failing checks in `tests.py`**

```python
pd, mp = rg.EXAMPLES["Prisoner's Dilemma"], rg.EXAMPLES["Matching Pennies"]
ok &= check("examples: PD payoffs are 5, 3, 1, 0", approx(pd.A, [[3, 0], [5, 1]]) and approx(pd.B, [[3, 5], [0, 1]]))
ok &= check("examples: opens on the PD", list(rg.EXAMPLES)[0] == "Prisoner's Dilemma")
ok &= check("cell label", rg.cell_label(pd, 0, 1) == "(C, D)")
for bad in ([[1, None], [0, 1]], [[1, float("nan")], [0, 1]], [[1, float("inf")], [0, 1]]):
    ok &= check(f"make_game rejects {bad}", raises(ValueError, rg.make_game, bad, [[0, 0], [0, 0]]))
ok &= check("make_game rejects 1x2 and 5x2", raises(ValueError, rg.make_game, [[1, 2]], [[1, 2]]) and raises(ValueError, rg.make_game, [[0, 0]] * 5, [[0, 0]] * 5))
g3 = rg.resize(pd, 3, 2)
ok &= check("resize keeps payoffs, new cells 0, names", approx(g3.A[:2], pd.A) and approx(g3.A[2], [0, 0]) and g3.row_names == ("C", "D", "Row 3"))
ok &= check("resize down keeps top-left", approx(rg.resize(g3, 2, 2).B, pd.B))
f = rg.feasible_set(pd)
ok &= check("PD feasible set is a quadrilateral with the 4 cell points", f.kind == "polygon" and len(f.vertices) == 4)
ok &= check("Matching Pennies feasible set is the segment (1,-1)-(-1,1)", rg.feasible_set(mp).kind == "segment" and sorted(map(tuple, np.round(rg.feasible_set(mp).vertices, 9))) == [(-1, 1), (1, -1)])
ok &= check("all-equal game: feasible set is a point", rg.feasible_set(rg.make_game([[2, 2], [2, 2]], [[2, 2], [2, 2]])).kind == "point")
ok &= check("collinear 3 points: segment endpoints", rg.feasible_set(rg.make_game([[0, 1], [2, 2]], [[0, 1], [2, 2]])).kind == "segment")
```
(`raises(exc, fn, *args)` is a small helper in `tests.py`.)

- [ ] **Step 3: Run to see it fail**

Run: `.venv/Scripts/python tests.py` → Expected: `ModuleNotFoundError` / `[FAIL]` lines.

- [ ] **Step 4: Implement `repeated.py` (Task 1 interfaces)**

`feasible_set`: dedupe points (round to 1e-9 relative to the payoff scale); 1 unique point → `"point"`; rank of centered points ≤ 1 → `"segment"` with the two extreme points along the line; else `scipy.spatial.ConvexHull`, vertices in hull order (counter-clockwise).

- [ ] **Step 5: Run to see it pass**

Run: `.venv/Scripts/python tests.py` → Expected: every line `[PASS]`, `ALL TESTS PASSED`, exit 0.

- [ ] **Step 6: Commit** — `git add -A && git commit -m "Game model, examples, resize and feasible set"` (copy the spec and plan in too).

---

### Task 2: Minimax values

**Files:** Modify `repeated.py`, `tests.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class Minimax: value: float; punisher_mix: np.ndarray`
- `minimax_row(g) -> Minimax`: `v1 = min_q max_i (A q)_i`, mix = Column's q.
- `minimax_col(g) -> Minimax`: `v2 = min_p max_j (pᵀB)_j`, mix = Row's p.
- `describe_mix(names: tuple[str, ...], mix: np.ndarray) -> str`: `"D"` when one entry ≥ 1−1e-9, else `"Heads 50%, Tails 50%"` (omit zero entries, whole percents unless a decimal is needed).

- [ ] **Step 1: Failing checks**

```python
ok &= check("CHECK PD: Row's minimax value is 1", approx(rg.minimax_row(pd).value, 1))
ok &= check("CHECK PD: Column's minimax value is 1", approx(rg.minimax_col(pd).value, 1))
ok &= check("PD: Column punishes with D", approx(rg.minimax_row(pd).punisher_mix, [0, 1]))
ok &= check("CHECK Matching Pennies: both minimax values are 0", approx(rg.minimax_row(mp).value, 0) and approx(rg.minimax_col(mp).value, 0))
ok &= check("CHECK Matching Pennies: it takes a 50/50 mixture", approx(rg.minimax_row(mp).punisher_mix, [.5, .5]) and approx(rg.minimax_col(mp).punisher_mix, [.5, .5]))
ok &= check("describe_mix", rg.describe_mix(("C", "D"), np.array([0, 1])) == "D" and rg.describe_mix(("Heads", "Tails"), np.array([.5, .5])) == "Heads 50%, Tails 50%")
# independent check: the maxmin (dual) LP gives the same value on 200 seeded random games (minimax theorem)
```
Write the dual as its own `linprog` inside `tests.py`: Row's value as `max_p min_j (pᵀA)_j`, Column's as `max_q min_i (B q)_i`, over `rng = np.random.default_rng(2026)`, sizes drawn from 2..4, integer payoffs −9..9.

- [ ] **Step 2: Run to see it fail** — `.venv/Scripts/python tests.py` → `[FAIL]`/AttributeError.

- [ ] **Step 3: Implement** with `scipy.optimize.linprog(method="highs")`: variables `(q, v)`, minimize `v`, `A q − v ≤ 0`, `Σq = 1`, `q ≥ 0`, `v` free. Clean the mix: clip tiny negatives, renormalize.

- [ ] **Step 4: Run to see it pass** → `ALL TESTS PASSED`.

- [ ] **Step 5: Commit** — `git commit -am "Minimax values over mixed strategies"`

---

### Task 3: One-shot Nash equilibria (vertex enumeration)

**Files:** Modify `repeated.py`, `tests.py`

**Interfaces:**
- Produces: `@dataclass(frozen=True) class Equilibrium: p: np.ndarray; q: np.ndarray; u1: float; u2: float; pure: bool`
- `nash_equilibria(g, tol=1e-9) -> list[Equilibrium]`: every extreme equilibrium, pure ones first in row-major order, then mixed.
- `has_continuum(g, eqs: list[Equilibrium], tol=1e-9) -> bool`
- `is_nash(g, p, q, tol=1e-9) -> bool`: no pure deviation gains more than tol for either player.
- `describe_eq(g, e: Equilibrium) -> str`: pure → `"(D, D)"`; mixed → `"Row: Heads 50%, Tails 50% · Column: Heads 50%, Tails 50%"`.

- [ ] **Step 1: Failing checks**

```python
e = rg.nash_equilibria(pd)
ok &= check("PD: the only one-shot equilibrium is (D, D) paying (1, 1)", len(e) == 1 and e[0].pure and approx([e[0].u1, e[0].u2], [1, 1]))
e = rg.nash_equilibria(mp)
ok &= check("Matching Pennies: one mixed equilibrium, 50/50 each, paying (0, 0)", len(e) == 1 and not e[0].pure and approx(e[0].p, [.5, .5]) and approx(e[0].q, [.5, .5]) and approx([e[0].u1, e[0].u2], [0, 0]))
sh = rg.make_game([[4, 0], [3, 3]], [[4, 3], [0, 3]])   # Stag Hunt
ok &= check("Stag Hunt: two pure + one mixed (3/4 Stag)", len(rg.nash_equilibria(sh)) == 3 and approx(rg.nash_equilibria(sh)[2].p, [.75, .25]))
deg = rg.make_game([[1, 1], [0, 0]], [[1, 1], [0, 0]])  # Column indifferent once Row plays row 1
ok &= check("degenerate game: extreme equilibria (R1,C1),(R1,C2) and the continuum is flagged", len(rg.nash_equilibria(deg)) == 2 and rg.has_continuum(deg, rg.nash_equilibria(deg)))
ok &= check("non-degenerate games are not flagged", not rg.has_continuum(pd, rg.nash_equilibria(pd)) and not rg.has_continuum(sh, rg.nash_equilibria(sh)))
# seeded random games (rng seed 7, 150 games, sizes 2..4, payoffs uniform -10..10):
#   every reported equilibrium passes an independent best-response check written in tests.py,
#   and the set matches nashpy.Game(A, B).vertex_enumeration() (compare sorted rounded (p, q)).
```

- [ ] **Step 2: Run to see it fail.**

- [ ] **Step 3: Implement.** Algorithm (Avis, Rosenberg, Savani & von Stengel 2010, brute force):

```
shift A, B so every entry > 0  (equilibria don't change)
P = {x ≥ 0 : Bᵀx ≤ 1}  (dimension m, m+n inequalities)
Q = {y ≥ 0 : A y ≤ 1}  (dimension n, m+n inequalities)
vertices of P: for each m-subset of its inequalities, solve them as equalities;
  keep the solution if it satisfies all inequalities (tol); drop x = 0; dedupe.
labels(x) = {i : x_i ≈ 0} ∪ {m+j : (Bᵀx)_j ≈ 1};  labels(y) = {i : (A y)_i ≈ 1} ∪ {m+j : y_j ≈ 0}
equilibria = all vertex pairs (x, y) with labels(x) ∪ labels(y) = {0..m+n−1};
  p = x/Σx, q = y/Σy, payoffs from the ORIGINAL A, B; dedupe.
```
`has_continuum`: true if, for some pair of distinct extreme equilibria E, F, the midpoint `((pE+pF)/2, (qE+qF)/2)` passes `is_nash`.

- [ ] **Step 4: Run to see it pass.**

- [ ] **Step 5: Commit** — `git commit -am "One-shot Nash equilibria by vertex enumeration"`

---

### Task 4: Smallest sustaining δ and the full analysis

**Files:** Modify `repeated.py`, `tests.py`

**Interfaces:**
- Produces: `delta_threshold(g, i, j, e: Equilibrium, tol=1e-9) -> float | None` (spec formula; `None` when a player gains by deviating but `e`'s payoff ≥ the cell payoff).
- `@dataclass(frozen=True) class Sustain: delta: float | None; threat: Equilibrium | None`
- `smallest_delta(g, i, j, eqs: list[Equilibrium]) -> Sustain`: min of `delta_threshold` over `eqs`, ties broken by list order.
- `sustainable(s: Sustain, delta: float, tol=1e-9) -> bool`: `s.delta is not None and delta >= s.delta - tol`.
- `nice_fraction(x: float, max_den: int = 12, tol=1e-9) -> str | None` and `format_delta(x: float) -> str` (`"1/2 (0.50)"`, `"0"`, or `"0.37"` when no simple fraction).
- `@dataclass(frozen=True) class Analysis: game: Game; feasible: FeasibleSet; mm_row: Minimax; mm_col: Minimax; equilibria: list[Equilibrium]; continuum: bool; sustain: dict[tuple[int, int], Sustain]`
- `analyze(g: Game) -> Analysis`

- [ ] **Step 1: Failing checks**

```python
a = rg.analyze(pd); cc = a.sustain[(0, 0)]
ok &= check("CHECK PD: cooperation needs exactly delta >= 1/2", approx(cc.delta, .5) and rg.sustainable(cc, 0.50) and not rg.sustainable(cc, 0.49))
ok &= check("PD: the threat is going back to (D, D)", cc.threat.pure and approx([cc.threat.u1, cc.threat.u2], [1, 1]))
ok &= check("PD: (D, D) is itself an equilibrium, needs delta 0", a.sustain[(1, 1)].delta == 0)
ok &= check("PD: (C, D) can't be sustained by going back to (D, D)", a.sustain[(0, 1)].delta is None)
ok &= check("Matching Pennies: no cell can be sustained", all(s.delta is None for s in rg.analyze(mp).sustain.values()))
ok &= check("format_delta", rg.format_delta(.5) == "1/2 (0.50)" and rg.format_delta(0) == "0" and rg.format_delta(0.3713) == "0.37")
# scale/sign invariance (Review Focus 3): A, B -> 1e4*A - 500, 1e4*B - 500 for PD, Stag Hunt and 50 seeded random games:
#   same equilibrium mixtures and same delta for every cell
# degenerate game (Review Focus 4): deg from Task 3, cell (0,0) and (0,1) are equilibria -> delta 0
# quantecon (optional, skip with a printed note if `import quantecon` fails):
#   RepeatedGame(NormalFormGame PD, 0.6).equilibrium_payoffs() contains (3,3); with delta 0.4 it doesn't
```

- [ ] **Step 2: Run to see it fail.**

- [ ] **Step 3: Implement** per the spec's "Smallest sustaining δ" section.

- [ ] **Step 4: Run to see it pass.**

- [ ] **Step 5: Commit** — `git commit -am "Smallest sustaining delta under Nash reversion"`

---

### Task 5: The chart

**Files:** Create `plots.py`; modify `tests.py`

**Before writing code:** load the `dataviz` skill and follow it (palette, marks, labels, contrast in light theme).

**Interfaces:**
- Consumes: `Analysis`, `sustainable`, `cell_label` from Task 4/1.
- Produces: `payoff_chart(an: Analysis, delta: float, chosen: tuple[int, int]) -> matplotlib.figure.Figure` and `label_groups(an: Analysis) -> list[tuple[float, float, str]]` (one entry per distinct payoff location; coincident cells merged into one label, e.g. `"(Row 1, Col 3), (Row 3, Col 1)"`; more than 3 coincident cells → `"9 cells"`).

Draws, per spec: feasible set (polygon fill, or a thick segment, or a single ring for a point); every cell point with its label; Row's minimax as a vertical line and Column's as a horizontal line, each labelled with its value; one-shot equilibria as a distinct marker (mixed ones included); cells sustainable at `delta` visibly different from the rest; the chosen cell emphasised; axis titles "Row's payoff" / "Column's payoff"; padded limits. No title inside the image (the app supplies headings).

- [ ] **Step 1: Failing checks** (`matplotlib.use("Agg")` at the top of the section)

```python
import plots
for name, g in [("PD", pd), ("MP", mp), ("all-equal", rg.make_game([[2, 2], [2, 2]], [[2, 2], [2, 2]])), ("3x3 zeros", rg.resize(rg.make_game([[0, 0], [0, 0]], [[0, 0], [0, 0]]), 3, 3))]:
    ok &= check(f"chart draws: {name}", isinstance(plots.payoff_chart(rg.analyze(g), 0.6, (0, 0)), matplotlib.figure.Figure))
ok &= check("coincident points get one merged label (Review Focus 2)", len(plots.label_groups(rg.analyze(rg.resize(rg.make_game([[0,0],[0,0]], [[0,0],[0,0]]), 3, 3)))) == 1)
ok &= check("PD: four separate labels", len(plots.label_groups(rg.analyze(pd))) == 4)
# 30 seeded random 4x4 games draw without error
```

- [ ] **Step 2: Run to see it fail.** **Step 3: Implement.** **Step 4: Run to see it pass.**

- [ ] **Step 5: Look at it.** Save PD, Matching Pennies and a random 4×4 chart to PNGs in a scratch folder and view them. Fix overlaps, contrast, crowding. Repeat until each reads at a glance.

- [ ] **Step 6: Commit** — `git add plots.py tests.py && git commit -m "Payoff chart"`

---

### Task 6: The app and its styling

**Files:** Create `app.py`, `style.css`, `head.html` (font include)

**Before writing code:** load `design-taste-frontend` (use its app-screen guidance) and `impeccable`; use `unslop-ui` and `emil-design-eng` while polishing. Respect the banned list in Global Constraints. Light theme, one restrained accent, real typographic hierarchy, generous spacing, plain-English copy.

**Interfaces:**
- Consumes: everything in `repeated.py` (via `importlib`) and `plots.payoff_chart`.
- App config: `marimo.App(width="full", css_file="style.css", html_head_file="head.html")` (if the WASM spike in Step 1 shows these don't survive the export, use what does, e.g. a `mo.Html("<style>…</style>")` cell, and note why in a code comment).

Behavior (state: one `mo.state` holding the current `Game`, starting at `EXAMPLES["Prisoner's Dilemma"]`):
- "Load an example" control (the two examples) → sets the game.
- Rows/Columns controls (2–4) showing the current size → `resize` and set the game.
- One payoff form (two number boxes per cell: Row's payoff, Column's payoff; strategy names as headers) with "Apply payoffs"; on a valid submit → `make_game` and set the game; on `ValueError` → show the message, keep the last good game.
- δ slider 0–0.99 step 0.01 (default 0.60). Cell picker listing `cell_label` for every cell (default `(0, 0)`; resets to `(0, 0)` if the old choice no longer exists).
- Chart from `payoff_chart(analyze(game), delta, chosen)`.
- Readouts: chosen cell (payoffs, `format_delta`, threat via `describe_eq`, sustained or not at the current δ, or "can't be sustained by going back to a one-shot equilibrium"); both minimax values with `describe_mix` of the punisher; list of one-shot equilibria with payoffs; a one-line note when `continuum` is true. A short one-line intro under the title.

- [ ] **Step 1: WASM spike (throwaway).** Minimal `app.py` with the loader cell, a styled heading, and one matplotlib plot; export and serve:

```bash
.venv/Scripts/python -m marimo export html-wasm app.py -o build --mode run && cp repeated.py plots.py build/
.venv/Scripts/python -m http.server --directory build 8765
```
Open `http://localhost:8765` in Chrome (chrome-devtools MCP). Confirm: the plot renders, scipy imports, the custom CSS and font apply. Record what had to change.

- [ ] **Step 2: Build the full app** to the behavior above.

- [ ] **Step 3: Smoke-run it** — `.venv/Scripts/python -m marimo export html app.py -o build/static.html` (runs every cell) → no cell errors in the output.

- [ ] **Step 4: Browser pass, desktop and phone width** (marimo run or the WASM build, in Chrome): reproduce the check in the UI (PD, (C, C): "1/2 (0.50)", sustained at 0.50, not at 0.49; Matching Pennies minimax 0 with 50/50); blank entry → message, last game kept (Review Focus 1); resize 2×2 → 3×3 → 2×2 after editing (Review Focus 5); 4×4 game readable. Screenshot each, critique against the banned list and the design skills, fix, repeat.

- [ ] **Step 5: Commit** — `git add app.py style.css head.html && git commit -m "Analyzer app and styling"`

---

### Task 7: Browser-build check and deploy workflow

**Files:** Create `check_browser.py`, `.github/workflows/deploy.yml`

**Interfaces:**
- `check_browser.py [--url URL]`: without `--url`, exports to `build/` (as in Task 6 Step 1, plus any style files the spike showed are needed), serves it on a free port, opens it in headless Chrome via playwright (`channel="chrome"`), waits up to 180 s for the chart image and the text "Smallest δ"; fails on any console error or `ModuleNotFoundError`; checks the custom font is the computed `font-family` of the page body. With `--url`, skips the export and checks that URL. Prints `[PASS]/[FAIL]` lines, exit 0/1.
- `deploy.yml`: Smead's workflow adapted: Python 3.12; `pip install marimo numpy scipy matplotlib nashpy uv`; `pip install quantecon || true`; `python tests.py`; `python -m marimo export html-wasm app.py -o site --mode run`; copy `repeated.py plots.py` (plus style files if needed) into `site/`; fail if missing; upload and deploy to Pages.

- [ ] **Step 1: Write `check_browser.py`; run it against a deliberately broken build** (temporarily skip copying `repeated.py`) → Expected: `[FAIL]`, exit 1.
- [ ] **Step 2: Run it normally** — `.venv/Scripts/python check_browser.py` → Expected: all `[PASS]`, exit 0.
- [ ] **Step 3: Write `deploy.yml`.** Validate it parses: `.venv/Scripts/python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/deploy.yml'))"` (install pyyaml in the venv if missing).
- [ ] **Step 4: Commit** — `git add check_browser.py .github/workflows/deploy.yml && git commit -m "Browser-build check and Pages deploy"`

---

### Task 8: README, final verification, publish

**Files:** Create `README.md`

README (for someone who doesn't code): what the app shows (the folk theorem idea in two sentences); the live link; how to use it step by step; how to read the chart; plain-word meanings of feasible set, minimax value, one-shot Nash equilibrium, δ, "sustained by going back to the one-shot equilibrium forever"; Smead's check and that `tests.py` reproduces it; run locally (`pip install -r requirements-dev.txt`, `python tests.py`, `marimo run app.py`, `python check_browser.py`); files list; "Built with Claude Code."; license line.

- [ ] **Step 1: Write README.md.**
- [ ] **Step 2: Full verification** — `.venv/Scripts/python tests.py` (ALL TESTS PASSED) and `.venv/Scripts/python check_browser.py` (all PASS).
- [ ] **Step 3: Commit** — `git add README.md && git commit -m "README"`
- [ ] **Step 4: Show Kai** the local build in Chrome and the test output. **Stop and get his OK before Step 5.**
- [ ] **Step 5 (after OK):** `gh repo create kaiwicke07/phil2001-repeated --public --source . --push`; enable Pages with source "GitHub Actions" (`gh api -X POST repos/kaiwicke07/phil2001-repeated/pages -f build_type=workflow`); watch the run (`gh run watch`).
- [ ] **Step 6:** `.venv/Scripts/python check_browser.py --url https://kaiwicke07.github.io/phil2001-repeated/` → all PASS. Add the live link to the README if it changed, commit and push.
