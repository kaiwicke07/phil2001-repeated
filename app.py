"""
app.py: the analyzer's screen (a marimo app). It only wires controls to
repeated.py (the math) and plots.py (the chart); read those two first.

    marimo run app.py      # the app, as students see it
    marimo edit app.py     # edit it

One piece of state, the current game, drives everything. The example menu,
the size menus and the payoff form each set it; every cell that reads it runs
again, so the menus, the form, the chart and the readouts always show the
same game. Payoffs are typed into ONE form with an "Apply payoffs" button
(Prof. Smead's fix: one live box per payoff dropped edits typed quickly).

Layout: style.css places the named cells (game_panel, facts, chart, ...)
side by side on a laptop and stacks them on a phone, where the narrower
chart_phone drawing replaces the chart.
"""
import marimo

__generated_with = "0.26.0"

app = marimo.App(width="full", css_file="style.css", html_head_file="head.html")


@app.cell
async def _():
    # Loading the modules, in the browser and out of it (the pattern from
    # rorysmead/phil2001-replicator, see its NOTES.md). In the browser build:
    #   1. the export bundles this notebook only, so the deploy copies
    #      repeated.py, plots.py and fonts/ next to index.html and this cell
    #      fetches them into Pyodide's file system;
    #   2. the fetch uses the ABSOLUTE url from mo.notebook_location();
    #   3. importlib hides the two modules from marimo's import scanner (which
    #      would look for them on PyPI), and matplotlib and scipy are imported
    #      here so the scanner installs them.
    # The fonts are binary, so they come through pyfetch, not open_url. If one
    # fails the chart falls back to DejaVu Sans and everything else still works.
    import importlib
    import sys

    import matplotlib  # noqa: F401  (declares the dependency for the WASM build)
    import numpy as np
    import scipy  # noqa: F401  (declares the dependency for the WASM build)

    import marimo as mo

    if sys.platform == "emscripten":
        import pathlib

        import pyodide.http

        _base = str(mo.notebook_location()).rstrip("/")
        for _name in ("repeated.py", "plots.py"):
            pathlib.Path(_name).write_text(
                pyodide.http.open_url(f"{_base}/{_name}").getvalue())
        pathlib.Path("fonts").mkdir(exist_ok=True)
        for _name in ("Geist-Regular.ttf", "Geist-Medium.ttf", "Geist-SemiBold.ttf"):
            try:
                _resp = await pyodide.http.pyfetch(f"{_base}/fonts/{_name}")
                _data = await _resp.bytes() if _resp.ok else b""
            except Exception:
                _data = b""
            if _data[:4] in (b"\x00\x01\x00\x00", b"true", b"OTTO"):   # a real font file
                pathlib.Path("fonts", _name).write_bytes(_data)
        if "." not in sys.path:
            sys.path.insert(0, ".")

    rg = importlib.import_module("repeated")
    plots = importlib.import_module("plots")
    return mo, np, plots, rg


@app.cell
def header(mo):
    mo.Html(
        """
        <header class="masthead">
          <h1>Repeated-Game Analyzer</h1>
          <p>Enter a two-player game to see which outcomes can last when it is
          played over and over, and how patient the players have to be.</p>
        </header>
        """
    )
    return


@app.cell
def _(mo, rg):
    # The current game. allow_self_loops lets the control that changed it
    # redraw too, so it shows the game's real values afterwards.
    get_game, set_game = mo.state(rg.EXAMPLES["Prisoner's Dilemma"], allow_self_loops=True)
    return get_game, set_game


@app.cell
def _(mo):
    # δ has its own cell, apart from everything that changes with the game, so
    # the slider is made once and keeps its value when the game changes.
    delta = mo.ui.slider(0, 0.99, step=0.01, value=0.60, show_value=True, debounce=True,
                         full_width=True, label="Discount factor δ")
    return (delta,)


@app.cell
def _():
    # The cell picked last. The picker writes it; when the game changes, the
    # picker is made again from it. A plain dict, not mo.state: nothing has to
    # run when it changes (the picker's value already drives the chart).
    picked = {"cell": (0, 0)}
    return (picked,)


@app.cell
def _(get_game, mo, rg, set_game):
    _OWN = "Your own game"
    _name = get_game().name
    _known = _name in rg.EXAMPLES
    example = mo.ui.dropdown(
        list(rg.EXAMPLES) if _known else [_OWN, *rg.EXAMPLES],
        value=_name if _known else _OWN,
        label="Example",
        on_change=lambda name: name in rg.EXAMPLES and set_game(rg.EXAMPLES[name]),
    )
    return (example,)


@app.cell
def _(get_game, mo, rg, set_game):
    _sizes = [str(k) for k in range(rg.MIN_SIZE, rg.MAX_SIZE + 1)]
    _m, _n = get_game().shape


    def _resize(m=None, n=None):
        g = get_game()
        set_game(rg.resize(g, m or g.shape[0], n or g.shape[1]))


    rows = mo.ui.dropdown(_sizes, value=str(_m), label="Rows",
                          on_change=lambda v: _resize(m=int(v)))
    cols = mo.ui.dropdown(_sizes, value=str(_n), label="Columns",
                          on_change=lambda v: _resize(n=int(v)))
    return cols, rows


@app.cell
def _(get_game, mo, np, rg, set_game):
    # The payoff form: two text boxes per cell (Row's payoff, then Column's),
    # all submitted together by "Apply payoffs". A bad entry is refused by
    # `validate` with read_payoffs' message, so the last good game stays.
    _g = get_game()
    _m, _n = _g.shape


    def _box(x):
        return mo.ui.text(value=f"{float(x):.10g}")


    def _read(values):
        rows = [[values[f"r{i}{j}"] for j in range(_n)] for i in range(_m)]
        cols = [[values[f"c{i}{j}"] for j in range(_n)] for i in range(_m)]
        return rg.read_payoffs(rows, cols, _g.row_names, _g.col_names)


    def _problem(values):
        try:
            _read(values or {})
        except (ValueError, KeyError) as err:
            return str(err)
        return None


    def _apply(values):
        if values is None:
            return
        A, B = _read(values)
        same = np.array_equal(A, _g.A) and np.array_equal(B, _g.B)
        set_game(rg.make_game(A, B, _g.row_names, _g.col_names, _g.name if same else ""))


    _boxes = {f"r{i}{j}": _box(_g.A[i, j]) for i in range(_m) for j in range(_n)}
    _boxes |= {f"c{i}{j}": _box(_g.B[i, j]) for i in range(_m) for j in range(_n)}
    _head = "".join(f'<th scope="col">{c}</th>' for c in _g.col_names)
    _body = "".join(
        f'<tr><th scope="row">{r}</th>'
        + "".join(f'<td><div class="pair">{{r{i}{j}}}{{c{i}{j}}}</div></td>' for j in range(_n))
        + "</tr>"
        for i, r in enumerate(_g.row_names))
    payoff_form = mo.Html(
        f'<table class="payoffs"><thead><tr><td></td>{_head}</tr></thead>'
        f"<tbody>{_body}</tbody></table>"
    ).batch(**_boxes).form(
        submit_button_label="Apply payoffs", bordered=False,
        validate=_problem, on_change=_apply)
    return (payoff_form,)


@app.cell
def _(get_game, rg):
    an = rg.analyze(get_game())
    return (an,)


@app.cell
def _():
    def num(x):
        """A payoff as the chart prints it: 3, 2.5, −1.33."""
        x = float(x)
        s = f"{round(x)}" if abs(x - round(x)) < 1e-9 else f"{x:.2f}".rstrip("0").rstrip(".")
        return s.replace("-", "−")
    return (num,)


@app.cell
def game_panel(cols, example, mo, payoff_form, rows):
    mo.Html(
        f"""
        <section class="card game" aria-label="Game">
          <h2>Game</h2>
          <div class="pickers">{example}{rows}{cols}</div>
          <p class="hint">Each cell holds Row's payoff, then Column's.</p>
          {payoff_form}
        </section>
        """
    )
    return


@app.cell
def facts(an, mo, num, rg):
    _g = an.game
    _minimax = "".join(
        f"<tr><th scope='row'>{who}<span class='sub'>{other} can hold {who} to this by playing "
        f"{rg.describe_mix(names, mm.punisher_mix)}</span></th><td class='num'>{num(mm.value)}</td></tr>"
        for who, other, mm, names in (("Row", "Column", an.mm_row, _g.col_names),
                                      ("Column", "Row", an.mm_col, _g.row_names)))


    def _name(e):
        if e.pure:
            return rg.describe_eq(_g, e)
        return (f"Row plays {rg.describe_mix(_g.row_names, e.p)}"
                f"<span class='sub'>Column plays {rg.describe_mix(_g.col_names, e.q)}</span>")


    _equilibria = "".join(
        f"<tr><th scope='row'>{_name(e)}</th><td class='num'>{num(e.u1)}</td>"
        f"<td class='num'>{num(e.u2)}</td></tr>"
        for e in an.equilibria)
    _note = ("<p class='note'>This game has infinitely many one-shot equilibria. The list shows the "
             "end points; the smallest δ already takes the rest into account.</p>"
             if an.continuum else "")
    mo.Html(
        f"""
        <section class="card facts" aria-label="Minimax values and one-shot equilibria">
          <section>
            <h2>Minimax values</h2>
            <p class="hint">The lowest payoff the other player can hold each player to.</p>
            <table><tbody>{_minimax}</tbody></table>
          </section>
          <section>
            <h2>One-shot equilibria</h2>
            <table>
              <thead><tr><th scope="col">Equilibrium</th><th scope="col" class="num">Row gets</th>
                <th scope="col" class="num">Column gets</th></tr></thead>
              <tbody>{_equilibria}</tbody>
            </table>
            {_note}
          </section>
        </section>
        """
    )
    return


@app.cell
def chart(an, cell, delta, mo, plots):
    _fig = plots.payoff_chart(an, delta.value, cell.value)
    mo.Html(f'<figure class="card chart wide" aria-label="Payoff chart">{mo.as_html(_fig)}</figure>')
    return


@app.cell
def chart_phone(an, cell, delta, mo, plots):
    # The same chart drawn narrower, so its text stays readable on a phone.
    # style.css shows this one on small screens and the one above elsewhere.
    _fig = plots.payoff_chart(an, delta.value, cell.value, compact=True)
    mo.Html(f'<figure class="card chart narrow" aria-label="Payoff chart">{mo.as_html(_fig)}</figure>')
    return


@app.cell
def controls(delta, get_game, mo, picked, rg):
    # The δ slider and the cell picker. This cell runs again when the game
    # changes (new cells to pick from); the last choice is kept while that
    # cell still exists, otherwise the picker goes back to the first cell.
    _g = get_game()
    _m, _n = _g.shape
    _i, _j = picked["cell"]
    if _i >= _m or _j >= _n:      # that cell went away with a resize
        picked["cell"] = (0, 0)
    cell = mo.ui.dropdown(
        {rg.cell_label(_g, i, j): (i, j) for i in range(_m) for j in range(_n)},
        value=rg.cell_label(_g, *picked["cell"]), label="Cell",
        on_change=lambda choice: picked.update(cell=choice))
    mo.Html(
        f"""
        <div class="card controls">
          <div class="delta">{delta}
            <p class="hint">How much each later round counts, compared with this one.</p>
          </div>
          <div class="cellpick">{cell}</div>
        </div>
        """
    )
    return (cell,)


@app.cell
def readout(an, cell, delta, mo, num, rg):
    _g = an.game
    _i, _j = cell.value
    _s = an.sustain[(_i, _j)]
    _label = rg.cell_label(_g, _i, _j)
    _on = rg.sustainable(_s, delta.value)
    if _s.delta is None:
        _need = "<dd class='none'>None</dd>"
        _why = "It can't be sustained by going back to a one-shot equilibrium."
    elif _s.delta <= 1e-9:
        _need = "<dd class='figure'>0</dd>"
        _why = ("It is a one-shot equilibrium. Neither player gains by switching away from it, "
                "so it lasts at any δ.")
    else:
        _threat = rg.describe_eq(_g, _s.threat)
        if not _s.threat.pure:
            _threat = f"the mixed equilibrium ({_threat})"
        _need = f"<dd class='figure'>{rg.format_delta(_s.delta)}</dd>"
        _why = (f"If either player deviates, both go back to {_threat} forever. "
                "That is the threat that holds it.")
    _status = (f"<span class='status'><span class='mark {'on' if _on else 'off'}'></span>"
               f"{'Sustained' if _on else 'Not sustained'}</span>")
    mo.Html(
        f"""
        <section class="card readout" aria-label="The chosen cell">
          <p class="lead">{_label} pays Row {num(_g.A[_i, _j])} and Column {num(_g.B[_i, _j])}.</p>
          <dl class="figures">
            <div><dt>Smallest δ that sustains it</dt>{_need}</div>
            <div><dt>At δ = {delta.value:.2f}</dt><dd>{_status}</dd></div>
          </dl>
          <p>{_why}</p>
        </section>
        """
    )
    return


if __name__ == "__main__":
    app.run()
