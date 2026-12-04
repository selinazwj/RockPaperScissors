# RockPaperScissors

DS340 final project (Selina Zhang, Zunaer Sharang): can we predict a person's next
Rock-Paper-Scissors move, and can an agent use those predictions to win?

We use the public data of Brockbank and Vul (2024): 217 people who each played 300 rounds
against one of seven rule-based bots ([hm_rps_public](https://github.com/erik-brockbank/hm_rps_public),
downloaded automatically). Players are split 151 / 33 / 33 into train, validation and test,
and every model is scored on the same 9,330 test rounds.

| Model (test set) | Accuracy | Cross-entropy |
|---|---|---|
| LSTM, last 10 rounds (mean of 3 seeds) | 65.92% | 0.718 |
| Count model, last 3 rounds | 62.64% | 0.797 |
| Outcome-aware Markov | 41.41% | 1.060 |
| Random | 33.33% | 1.099 |

## Reproduce everything

Python 3.10 or newer. In Colab, run `!git clone https://github.com/selinazwj/RockPaperScissors`
and `%cd RockPaperScissors` first, then the same commands with `!` in front.

```
pip install -r requirements.txt matplotlib nbconvert ipykernel

# 1. Data: clean the raw data and check the frozen split (Zunaer)       ~5 s
python scripts/prepare_part1.py            # writes part1_outputs/

# 2. Sanity checks                                                      ~30 s
python tests/test_core.py

# 3. LSTM: history length (E1), inputs (E2), tuning, model selection,
#    and one test-set run (E3) (Selina)                                 ~10 min on CPU
python scripts/run_lstm_experiments.py     # writes results/ (Tables 2, 4, 5, 6)
python scripts/make_figure3.py             # Figure 3
python scripts/make_appendix_figures.py    # Figures A1 to A3, ~1 min

# 4. Behaviour, baselines, paired intervals, agents and head-to-head (Zunaer)
python -m jupyter nbconvert --to notebook --execute DS340Final.ipynb \
       --output DS340Final.executed.ipynb --ExecutePreprocessor.timeout=900
```

Step 4 runs the notebook's Parts 1 to 6 and writes `part2_outputs` to `part6_outputs`
(Figures 1, 2, 4, 5, 6 and Tables 1, 3, 4, 7). See [REPRODUCE.md](REPRODUCE.md) for what
each part writes. The notebook reads the LSTM test predictions and checkpoint from the
`selina/lstm-and-agents` branch on GitHub, so it gives the same numbers without retraining;
keep that branch.

The results of step 3 are committed in `results/` (see `results/SUMMARY.md`), so steps 1
and 3 can be skipped if you only want to check the numbers. The LSTM is trained on CPU with
fixed seeds; `make_appendix_figures.py` retrains the final model and checks that it matches
the saved test accuracy.

## Live demo: beat our bot

`docs/index.html` is a phone-friendly page where you play 20 rounds against the 3-round
version of our LSTM, which runs in the browser. It is served by GitHub Pages at
https://selinazwj.github.io/RockPaperScissors/. Rebuild it with `python scripts/build_demo.py`.

## Where things are

| Path | What | Owner |
|---|---|---|
| `scripts/prepare_part1.py`, `participant_split.csv`, `table_1.csv` | Cleaning, frozen participant split, Table 1 | Zunaer |
| `DS340Final.ipynb`, `REPRODUCE.md` | Behaviour analysis, baselines, paired bootstrap intervals, simulated opponents, online-only agent, agent games, head-to-head | Zunaer |
| `rps/data.py` | Reads the Part 1 outputs, builds LSTM input windows | Selina |
| `rps/lstm.py` | LSTM model, training with early stopping | Selina |
| `rps/evaluate.py` | Accuracy, cross-entropy, per-round results | Selina |
| `rps/game.py`, `rps/agents.py` | Agent interface, expected-reward move choice, game loop, static and blended agents | Selina |
| `scripts/run_lstm_experiments.py`, `scripts/run_hparam_search.py` | E1, E2, tuning, selection, E3 | Selina |
| `scripts/make_figure3.py`, `scripts/make_appendix_figures.py` | Figure 3, Figures A1 to A3 | Selina |
| `scripts/run_agent_games.py` | Quick check of the agents against a random opponent | Selina |
| `scripts/build_demo.py`, `docs/` | Web demo (3-round LSTM in the browser) | Selina |
| `tests/test_core.py` | Sanity checks for windows, scoring and agents | Selina |

## Conventions

* Moves are ints: 0 = rock, 1 = paper, 2 = scissors. Outcomes: 0 = win, 1 = tie, 2 = loss,
  from the human's point of view. -1 marks a timeout.
* Every predictor returns an (N, 3) probability array, scored only on `eligible_target`
  rounds (round 11 onward, with the round and its previous 10 rounds all valid).
* Settings are chosen on the validation players only; the test players are scored once.

## Use of AI tools

Parts of the code were drafted with AI assistance (Claude, ChatGPT, Codex) and reviewed
and run by the team.
