# Repeated-Game Analyzer

A teaching tool for PHIL 2001, *Ethics and Evolutionary Games* (Prof. Rory Smead). It is Project 5 from the course's project list, built by Kai Wicke.

Open it in your browser, with nothing to install: https://kaiwicke07.github.io/phil2001-repeated/

The first load can take a minute while your browser sets up Python.

![The app on the Prisoner's Dilemma, with (C, C) chosen at δ = 0.60](docs/screenshot.png)

## What it shows

Played once, most games have only a few stable outcomes. Played over and over by patient players, many more can last: any outcome that gives each player more than the least the other could hold them to. This is the folk theorem. You type in a two-player game (two to four strategies each), and the app draws every outcome, marks the least each player can be held to, and works out how patient the players must be to keep each outcome going.

## How to use it

1. Open the app. It starts on the Prisoner's Dilemma.
2. Choose a game. Pick one from the Example menu (the Prisoner's Dilemma or Matching Pennies), or set Rows and Columns and type your own payoffs. Each cell has two boxes: Row's payoff first, then Column's. Click Apply payoffs. If a box is empty, isn't a number, or is beyond a trillion either way, the app says which box and keeps the last good game.
3. Choose a cell from the Cell menu next to the slider. The box below it gives the smallest δ that sustains that cell and the threat that holds it (and the largest δ, if the cell only holds in a band).
4. Move the δ slider. The box says whether the chosen cell is sustained at that δ, and the chart fills in every cell that is.

The cards under the game list each player's minimax value, with the strategy that holds them there, and the game's one-shot equilibria.

## How to read the chart

Each point is one cell of the game, placed at its payoffs: Row's payoff across, Column's up. In the Prisoner's Dilemma, (C, C) sits at (3, 3) and (D, C) at (5, 0).

- The grey shape is the feasible set.
- The dashed vertical line is Row's minimax value, and the dashed horizontal line is Column's.
- A filled blue dot is a cell sustained at the slider's δ. A hollow grey ring is a cell that isn't. Cells with the same payoffs share one dot, filled if any of them is sustained; the chosen cell's dot shows that cell alone.
- An open diamond is a one-shot Nash equilibrium. A mixed one can sit inside the grey shape, away from every cell.
- The large black ring is the cell picked in the Cell menu.

The folk theorem is about the part of the grey shape that lies above the horizontal line and to the right of the vertical one.

## What the words mean

The examples use the Prisoner's Dilemma from the project's check. Both cooperating, (C, C), pays 3 each. Both defecting, (D, D), pays 1 each. A defector facing a cooperator gets 5 and the cooperator gets 0.

The *feasible set* is every pair of average payoffs the players could get by mixing cells over many rounds. Taking turns between (C, D) and (D, C) gives each player 2.5 on average, a point inside the grey shape.

A player's *minimax value* is the lowest payoff the other player can hold them to, if the other player only tries to hurt them and they answer as well as they can. If Column plays D, Row's best answer is D, which pays 1, so Row's minimax value is 1. Column's is 1 for the same reason. Sometimes the punisher has to mix: in Matching Pennies, any single strategy can be beaten, and only a 50/50 mix holds the other player to 0. The app works out minimax values over mixed strategies.

A *one-shot Nash equilibrium* is a choice for each player (one strategy or a random mix) such that, in a game played once, neither player gains by changing their own choice. The Prisoner's Dilemma has one, (D, D). Matching Pennies has one mixed equilibrium: each player picks 50/50, which pays 0 each.

*δ* (delta), the discount factor, is how much the next round counts compared with this one, a number between 0 and 1. At δ = 0.6 the next round counts 60% as much as this one, the round after that 36%, and so on. Higher δ means more patient players.

A cell is *sustained by going back to the one-shot equilibrium forever* when the players play it every round and neither gains by deviating, given the threat that after any deviation both will play a one-shot equilibrium in every round from then on. (This threat is also called the grim trigger.) In the Prisoner's Dilemma, cooperating forever is worth 3 + 3δ + 3δ² + ... to each player. Defecting pays 5 now and then 1 in every later round, worth 5 + δ + δ² + ... in all. The first is at least as big exactly when δ ≥ 1/2.

## How the app finds the smallest δ

For the chosen cell, the app tries, as the threat, every one-shot equilibrium it lists, mixed ones included. It uses the one that needs the least patience and shows the smallest δ that threat needs. Usually the cell then stays sustained for every larger δ: (C, C) is sustained at 0.50 and not at 0.49. But some cells hold only in a band. That happens when a player likes the threat better than the cell: once δ is high enough, they deviate on purpose to set the threat off. In Prof. Smead's example, A = [[2, 0], [0, 3]] and B = [[2, 3], [0, 1]], the top-left cell holds only for 1/2 ≤ δ ≤ 2/3: Column needs δ ≥ 1/2 not to switch, and above 2/3 Row would rather switch, because going back to the bottom-right cell pays Row 3, more than the cell's 2. The box then also shows the largest δ, and it explains who breaks the cell above it. The app checks every equilibrium as a threat and counts the cell as sustained at any δ where at least one of them works. The decimal shown never rounds down past a slider stop. If two decimals would fall below the smallest δ, or would read 1.00, it gets a third, rounded up unless it is a simple fraction, so 1/3 shows as 1/3 (0.333): Not sustained at 0.33, Sustained at 0.34. Very close to 1 it can take more (0.9995 stays 0.9995). Every slider stop at or above the decimal shown sustains the cell, and every stop below it doesn't. A cell that is itself a one-shot equilibrium, like (D, D), needs δ = 0.

The app says Never when no one-shot equilibrium works as a threat. In the Prisoner's Dilemma, (D, C) pays Column 0, and going back to (D, D) would pay Column 1, so the threat holds nothing over Column: switching to D pays 1 now and 1 in every round after. Every cell of Matching Pennies shows Never for the same reason: in each one a player gets −1, and the 50/50 equilibrium would pay them 0. A threat also doesn't count when a player likes it better than the cell, since a patient player would then deviate on purpose to set it off.

Going back to a one-shot equilibrium is one threat among several. The folk theorem also allows harsher ones, such as holding a player down to their minimax value, so a cell in the folk theorem's part of the chart can still show Never here.

## Prof. Smead's check

The project's check and what the app gives:

- Prisoner's Dilemma with payoffs 5, 3, 1, 0: (C, C) is sustained exactly when δ ≥ 1/2. The app shows 1/2 (0.50), with going back to (D, D) as the threat.
- In that game both minimax values are 1.
- Matching Pennies: both minimax values are 0, and holding a player to 0 takes the 50/50 mix.

`tests.py` reproduces all three. These are its lines that start with CHECK:

```
[PASS] CHECK PD: Row's minimax value is 1
[PASS] CHECK PD: Column's minimax value is 1
[PASS] CHECK Matching Pennies: both minimax values are 0
[PASS] CHECK Matching Pennies: holding the other player to 0 takes a 50/50 mixture
[PASS] CHECK PD: cooperation is sustained exactly when delta >= 1/2
```

The last one also tests δ = 0.49, where (C, C) must not be sustained. Other checks compare the math with independent sources on seeded random games: the equilibria with nashpy, and the minimax values with the maxmin linear program (the two must agree by the minimax theorem). If quantecon is installed, one more check uses it to confirm that (3, 3) is an equilibrium payoff of the repeated Prisoner's Dilemma at δ = 0.6 and not at 0.4. The deploy runs `tests.py` and stops if any check fails, so a wrong number can't reach the live page.

## Run it on your own computer

You need Python 3.12 or newer (the version the deploy tests on). In a terminal, in this folder:

```
pip install -r requirements-dev.txt
python tests.py          # the checks; every line should start [PASS]
marimo run app.py        # the app, in your browser
python check_browser.py  # builds the browser version and checks it in Chrome
```

`check_browser.py` needs Google Chrome installed. Playwright drives the Chrome already on your computer, so there is no separate browser to download. marimo is pinned to 0.26.0 because `style.css` depends on that version's page markup.

## Files

- `README.md`: this page.
- `app.py`: the screen (a marimo app). It wires the menus, payoff boxes, slider and readouts to the next two files.
- `repeated.py`: the math: feasible set, minimax values, one-shot equilibria and the smallest δ for each cell. No drawing.
- `plots.py`: the chart. Drawing only; every number comes from `repeated.py`.
- `style.css`: the page's layout and look when the app runs.
- `head.html`: loads the Geist typeface for the page.
- `fonts/`: the Geist font files the chart uses, with their license.
- `tests.py`: the checks, Prof. Smead's included.
- `check_browser.py`: builds the browser version, opens it in Chrome and checks that the chart and readouts appear with no errors.
- `requirements-dev.txt`: the Python packages for the tests and the browser check.
- `.github/workflows/deploy.yml`: on each push to main, runs the tests and every cell of the app, builds the browser version and publishes it on GitHub Pages.
- `LICENSE`: the MIT license.
- `docs/`: the screenshot above, plus the design and build plan the app was made from (in `docs/superpowers/`).

## License

MIT, Copyright (c) 2026 Kai Wicke. See [LICENSE](LICENSE). The Geist typeface is by Vercel, under the SIL Open Font License ([fonts/OFL.txt](fonts/OFL.txt)).

Built with Claude Code.
