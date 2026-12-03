# Repeated-Game Analyzer: design

Date: 2026-12-03 · Author: Kai Wicke (built with Claude Code) · Status: draft for approval

## Intent and why

PHIL 2001 (Ethics and Evolutionary Games, Prof. Rory Smead) has a class project where students earn
points by contributing to the course's tools. Smead posted a list of coding projects; this builds
**Project 5, the repeated-game analyzer**, as written in his spec. Kai wants it as insurance points
for the 30-point project (a new app is "usually worth up to 10"), alongside the course website he
already built (Project 6).

Smead's spec, verbatim in substance:

> Play a game once and only a few outcomes are equilibria. Repeat it and many more are. The folk
> theorem says: any outcome that gives each player more than the other could hold them down to, as
> long as the players are patient enough. The app shows this for any two-player game.
>
> **Start.** The user types in a game. Plot each cell as a payoff point. Shade the feasible set. Mark
> each player's minimax value (computed over mixed strategies) and the one-shot Nash equilibria. Add a
> slider for the discount factor δ. For a chosen cell, report the smallest δ at which it can be
> sustained by the threat of going back to the one-shot equilibrium forever.
>
> **Check.** Prisoner's Dilemma with payoffs 5, 3, 1, 0. Cooperation is sustained exactly when
> δ ≥ 1/2. Each minimax value is 1. Matching Pennies: the minimax value is 0, and it takes a mixture.

General rules from the same post: AI is allowed (say which tools); what counts is what the app does
and whether the code is right (Smead will use AI to help evaluate it); write a readme for someone who
doesn't code; include a test that reproduces the check; seed random runs; Python preferred. Our apps
run Python in the browser; pygambit, egttools and quantecon may not load there, so use them only in
tests. Packages suggested: numpy, scipy (linear programs for minimax, convex hulls for feasible sets),
matplotlib, marimo, nashpy/pygambit (Nash), quantecon (a check for project 5).

**Who uses it:** PHIL 2001 students, most of whom don't code, opening it in a browser with nothing to
install. **Who judges it:** Smead, reading the code and running the tests.

## Goals

1. Do exactly Smead's "Start" list for any two-player game, and pass his "Check" in automated tests.
2. Work reliably in the browser from GitHub Pages: no blank page, no wrong numbers.
3. Look designed, not generic or AI-made, while staying clear for students.
4. Fit next to Smead's two tools: same stack and file pattern, so he can read and edit it like his own.

## Non-goals (Kai: "just do what is asked only")

- No "Later" items: no exact subgame-perfect payoff sets, no harsher punishments, no Tit-for-Tat.
- No vampire-bat or other extra presets beyond the two games named in the check (see Builder's calls).
- No Colab notebook, CITATION.cff, CONTRIBUTING.md or NOTES.md (Smead's repos have them; this spec
  doesn't ask for them).
- Not adding it to the course website in this build (a separate, later change if Kai wants).

## Anti-goals (a failure even if it technically works)

- A blank or broken page in the browser build (the failure mode Smead's NOTES.md documents).
- Any number that's wrong or that disagrees with the checks.
- The generic AI look: dark background with one neon accent, gradient cards, glassy panels, emoji,
  small uppercase monospace labels, 01/02/03 numbering, decorative icons, vague marketing copy.
- Features nobody asked for.

## Constraints

- **Stack:** Python, marimo app (`marimo.App`), numpy, scipy, matplotlib. Exported with
  `marimo export html-wasm` and hosted on GitHub Pages. Everything the app imports must load in
  Pyodide (numpy, scipy, matplotlib do). nashpy and quantecon only in tests.
- **Browser-build rules learned in Smead's repos (must follow):** the WASM export bundles the
  notebook, not the modules it imports, so the deploy copies the model and plot modules next to
  `index.html`, `app.py` fetches them at runtime via the absolute `mo.notebook_location()` URL, loads
  them with `importlib` (so marimo's loader doesn't hunt PyPI for them), and imports matplotlib/scipy
  directly in `app.py` so the loader installs them. See `rorysmead/phil2001-replicator` `app.py` and
  `NOTES.md`.
- **Payoff entry is one form with an Apply button** (Smead's fix: one live box per entry dropped
  updates when typing fast).
- **Tests:** a `tests.py` in Smead's style: plain `python tests.py`, one `[PASS]/[FAIL]` line per
  check, non-zero exit on failure; the deploy runs it and stops on a failure. Seeded randomness.
- **Disclosure:** one line in the readme: built with Claude Code.
- **License:** MIT, matching the course tools, so the work can be merged into the course set.
- **Timing:** submit by about Thu 12/10 (project due on Canvas Thu 12/17 noon; finals 12/14-12/18).
- **Outward-facing steps need Kai's OK:** creating the public GitHub repo, pushing, turning on Pages.

## Approaches considered

1. **marimo + matplotlib + custom page styling** (picked by Kai). Same stack as Smead's tools and
   already proven in his browser pipeline. Styled via marimo's custom CSS (and a font include), with a
   carefully drawn chart. Trade-off: the chart is an image, so the cell is picked from a menu, not by
   clicking a point.
2. **marimo + Altair (interactive chart).** Hover and click-to-select; nicer feel, but a riskier
   dependency in the browser build. Not picked.
3. **JavaScript web app.** Full design control, but breaks "Python preferred", consistency with the
   course tools, and Python tests. Ruled out.

## What gets built

### The model (`repeated.py`, no plotting)

For a bimatrix game with row payoffs `A` and column payoffs `B` (each m×n, 2 ≤ m, n ≤ 4):

- **Payoff points:** one point `(A[i,j], B[i,j])` per cell, labelled by strategy names.
- **Feasible set:** convex hull of the payoff points (scipy `ConvexHull`). Must handle the degenerate
  shapes: all points equal (a point) and collinear points (a segment; Matching Pennies is a segment
  from (1,−1) to (−1,1), where `ConvexHull` raises).
- **Minimax values over mixed strategies:** Row's value `v1 = min_q max_i (A q)_i` and the column
  mixture `q*` that achieves it; Column's value `v2 = min_p max_j (pᵀ B)_j` and the row mixture `p*`.
  Solved as linear programs with scipy `linprog`. Report the punishing mixture too ("Column holds Row
  to 1 by playing D"), since the check stresses that Matching Pennies takes a mixture.
- **One-shot Nash equilibria:** every extreme equilibrium, pure and mixed, by brute-force vertex
  enumeration of the two best-response polytopes, written in numpy (cheap at 4×4). Each comes with
  both mixtures and the expected payoffs. Tolerances for ties; duplicates merged. Vertex enumeration
  (not plain support enumeration) is used so degenerate games are handled: if equilibria form a
  continuum, the app lists the extreme ones and says the game is degenerate. This keeps the smallest
  δ exact even then: within a block of equilibria, Row's payoff depends only on Column's mixture and
  Column's only on Row's, each linearly, so the smallest δ falls on an extreme equilibrium.
- **Smallest sustaining δ for a cell (Nash reversion, "grim trigger"):** for cell (i,j) and a one-shot
  equilibrium E with payoffs (e1, e2), player 1's best one-shot deviation is `d1 = max_k A[k,j]`.
  The cell is sustained when `A[i,j] ≥ (1−δ)·d1 + δ·e1`, giving `δ1 = (d1 − A[i,j]) / (d1 − e1)` if
  `d1 > A[i,j]`, and `δ1 = 0` if no deviation gains. Same for player 2 with `d2 = max_l B[i,l]`.
  `δ*(E) = max(δ1, δ2)`. If a player gains by deviating but `e ≥` the cell payoff, or `δ* ≥ 1`, the
  cell can't be sustained by reverting to E. (Added in the build: the same goes when a player who gains
  nothing by deviating still likes E better than the cell, `e >` cell payoff, since a patient enough player
  then switches on purpose to set E off. That keeps "sustained exactly when δ ≥ δ*" true.) The reported answer is the **smallest δ* over all
  one-shot equilibria** (pure and mixed), naming the equilibrium used as the threat. Weak inequality:
  sustained exactly when δ ≥ δ*, matching "exactly when δ ≥ 1/2".
- **Display of δ*:** a decimal, plus a simple fraction when δ* is one (e.g. "1/2 (0.50)").

### The picture (`plots.py`, matplotlib only, no math)

One chart, Row's payoff on x, Column's on y:
- the feasible set shaded (or drawn as a segment/point when degenerate);
- each cell as a labelled point;
- Row's minimax value as a vertical line, Column's as a horizontal line, labelled;
- one-shot Nash equilibria as a distinct marker (mixed ones can sit inside the set);
- cells sustainable at the current slider δ visibly set apart from those that aren't;
- the chosen cell emphasised.

Colour-blind-safe palette, readable label sizes, labels that don't collide when points coincide, a
legend or direct labels, sensible padding around the data.

### The app (`app.py`, marimo)

Rough layout (laptop first; must not break on a phone):

```
Repeated Game Analyzer
One line: what the app shows.

[ Game ]                         [ Chart: payoff points, feasible set,     ]
 Example: (Prisoner's Dilemma v)  [ minimax lines, Nash markers,            ]
 Rows [2]  Columns [2]            [ cells sustainable at δ highlighted      ]
            C         D           [                                          ]
   C   (3 , 3)   (0 , 5)          δ  ────────●──────  0.60
   D   (5 , 0)   (1 , 1)          Cell: (C, C) v
 [ Apply payoffs ]                (C, C) pays (3, 3). Smallest δ: 1/2 (0.50),
                                  threat: go back to (D, D) forever.
                                  At δ = 0.60 it can be sustained.
 Minimax: Row 1 (Column plays D) · Column 1 (Row plays D)
 One-shot Nash equilibria: (D, D) pays (1, 1)
```

- Game size: rows and columns, 2-4 each. Each cell holds Row's payoff and Column's payoff; all entries
  in one form with "Apply payoffs".
- δ slider from 0 to 0.99.
- Cell picker listing every cell.
- Readouts: chosen-cell result, minimax values with punishing mixtures, list of one-shot equilibria.
- Clear messages for bad input (blank or non-numeric entries).

### Tests (`tests.py`)

Must include, at minimum:
- **Smead's check:** PD with T=5, R=3, P=1, S=0: (C,C) needs exactly δ ≥ 1/2 (and is not sustained
  at δ just below); both minimax values are 1. Matching Pennies: both minimax values are 0, and the
  punishing strategy is the 50/50 mixture, not a pure strategy.
- Matching Pennies' feasible set is a segment and doesn't crash; a game with all-equal payoffs
  doesn't crash.
- A cell that is itself a one-shot equilibrium needs δ* = 0; a cell that can't be sustained says so.
- Independent cross-checks on seeded random games: every reported Nash equilibrium has no profitable
  deviation; the equilibrium set matches nashpy on non-degenerate games; minimax matches the dual
  (maxmin) linear program (equal by the minimax theorem). nashpy is required for the tests (installed
  in the deploy); quantecon is an extra check that is skipped, with a printed note, if it won't install.

Separately, **a browser-build check** (its own script, not part of `tests.py`, because the export
doesn't exist yet when `tests.py` runs): export the WASM page, serve it locally, open it in headless
Chrome, and confirm the chart and readouts appear with no errors. Run before every push; the deploy
keeps Smead's "fail if the modules are missing" step.

### Repo and deploy

`C:\Users\kaiwi\phil2001-repeated`, later `kaiwicke07/phil2001-repeated` (public), with:
`repeated.py`, `plots.py`, `app.py`, `tests.py`, `README.md`, `LICENSE`, a CSS file for styling,
`requirements` for tests, and `.github/workflows/deploy.yml` adapted from Smead's (run tests, export
WASM, copy modules next to `index.html`, fail if missing, deploy to Pages).

README for non-coders: what the app does, how to use it (step by step), how to read the chart, what
"minimax", "feasible set" and "δ" mean in plain words, the check results, how to run the tests, the
tools used (one line), license.

## Builder's calls (marked so Kai can strike any)

- **Two example games**, both taken from the check: the Prisoner's Dilemma with 5, 3, 1, 0 and
  Matching Pennies. They let anyone reproduce the check in the app. The app opens on the PD.
- Strategy names: the examples use their own (C/D, Heads/Tails); typed-in games use "Row 1…" and
  "Col 1…". No name editing.
- Game sizes 2-4 per player.
- Threat = the one-shot equilibrium that gives the smallest δ*, mixed equilibria included.
- The δ slider also highlights every cell sustainable at the current δ (so the slider shows something
  on the chart, not just a number).
- Repo name `phil2001-repeated`. LICENSE line: "Kai Wicke".
- δ slider step 0.01. When the game size changes, kept cells keep their payoffs and new cells start
  at 0.
- Whether marimo's export includes the custom CSS gets verified early in the build; if it doesn't,
  the styling is injected another way that does survive the export.

## Left to the builder

Visual design within the anti-goals (use the design skills: design-taste-frontend, impeccable,
unslop-ui, emil-design-eng, dataviz for the chart); exact layout and copy; tolerance values; code
structure inside each module; how the browser-build check is run (e.g. headless Chrome on a local
server).
