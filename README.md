# RockPaperScissors

DS340 final project (Selina Zhang, Zunaer Sharang): can we predict a person's next
Rock-Paper-Scissors move, and can an agent use those predictions to win?

We use the public data of Brockbank and Vul (2024): 217 people who each played 300 rounds
against one of seven rule-based bots ([hm_rps_public](https://github.com/erik-brockbank/hm_rps_public),
downloaded automatically). Players are split 151 / 33 / 33 into train, validation and test,
and every model is scored on the same 9,330 test rounds.

| Model (test set, paper Table 3) | Accuracy | Cross-entropy |
|---|---|---|
| LSTM, last 10 rounds (mean of 3 seeds) | 65.92% | 0.718 |
| Count model, last 3 rounds | 62.64% | 0.797 |
| Outcome-aware Markov | 41.41% | 1.060 |
| Random | 33.33% | 1.099 |

The LSTM beats the three-round count model by 3.27 percentage points (paired participant
bootstrap 95% interval 1.68 to 5.13) and the outcome-aware Markov model by 24.50 points
(15.97 to 34.05).

**Try it:** play 20 rounds against a 3-round version of our LSTM at
https://selinazwj.github.io/RockPaperScissors/ (runs in your browser).

## Reproduce everything

Python 3.10 or newer. In Colab, run `!git clone https://github.com/selinazwj/RockPaperScissors`
and `%cd RockPaperScissors` first, then the same commands with `!` in front.

```
pip install -r requirements.txt matplotlib scikit-learn nbconvert ipykernel

# 1. Data: clean the raw data and check the frozen split (Zunaer)          ~5 s
python scripts/prepare_part1.py              # writes part1_outputs/

# 2. Sanity checks                                                         ~30 s
python tests/test_core.py

# 3. LSTM: history length (E1), inputs (E2), tuning, model selection,
#    and one test-set run (E3) (Selina)                                    ~10 min on CPU
python scripts/run_lstm_experiments.py       # writes results/
python scripts/make_figure2.py               # Figure 2
python scripts/make_appendix_figures.py      # Figures A4 to A6, ~1 min

# 4. Behaviour, baselines, paired intervals, agents, head-to-head and
#    follow-up analyses (Zunaer)
python -m jupyter nbconvert --to notebook --execute DS340Final.ipynb \
       --output DS340Final.executed.ipynb --ExecutePreprocessor.timeout=900
```

The notebook is saved with its outputs, so every number and figure from step 4 can be read
on GitHub without running anything. The results of step 3 are committed in `results/` (see
`results/SUMMARY.md`), so you can skip it if you only want to check the numbers. The LSTM
is trained on CPU with fixed seeds; `make_appendix_figures.py` retrains the final model and
checks that it matches the saved test accuracy. The notebook in step 4 reads the LSTM test
predictions and checkpoint from the `selina/lstm-and-agents` branch on GitHub, so keep that
branch. See [REPRODUCE.md](REPRODUCE.md) for what each notebook part writes.

## Where each result in the paper comes from

| Paper | Made by |
|---|---|
| Table 1 (dataset after cleaning) | `scripts/prepare_part1.py`, notebook Part 1 |
| Table 2, Figure 1, Figure A1 (human behaviour, RQ1) | notebook Part 2 |
| Table 3 (next-move prediction), Figure A2 (accuracy by bot) | notebook Parts 3 and 4, using `results/lstm_test_rounds.csv` |
| Figure 2 and the E1/E2 numbers in the text (history length, inputs) | `scripts/run_lstm_experiments.py`, `scripts/make_figure2.py` |
| Table 4 (LSTM development history) | `scripts/run_lstm_experiments.py` (`results/lstm_validation.csv`, `results/lstm_hparams.csv`) |
| Table 5, Figure 3 (agents vs simulated opponents, RQ3) | notebook Part 5 |
| Figure A3 (head-to-head, RQ4) | notebook Part 6 |
| LSTM vs count model interval, post-switch Switcher reward | notebook Part 7 |
| Figures A4 to A6 (loss curves, confusion matrix, per-player accuracy) | `scripts/make_appendix_figures.py` |
| 3-round LSTM at 63.0% test accuracy ("Why the LSTM beats the baselines") | `scripts/build_demo.py` (prints its validation and test scores) |

## Where things are

| Path | What | Owner |
|---|---|---|
| `scripts/prepare_part1.py`, `participant_split.csv`, `table_1.csv` | Cleaning, frozen participant split, Table 1 | Zunaer |
| `DS340Final.ipynb`, `REPRODUCE.md` | Behaviour analysis, baselines, paired bootstrap intervals, simulated opponents, online-only agent, agent games, head-to-head, follow-up analyses | Zunaer |
| `rps/data.py` | Reads the Part 1 outputs, builds LSTM input windows | Selina |
| `rps/lstm.py` | LSTM model, training with early stopping | Selina |
| `rps/evaluate.py` | Accuracy, cross-entropy, per-round results | Selina |
| `rps/game.py`, `rps/agents.py` | Agent interface, expected-reward move choice, game loop, static and blended agents | Selina |
| `scripts/run_lstm_experiments.py`, `scripts/run_hparam_search.py` | E1, E2, tuning, selection, E3 | Selina |
| `scripts/make_figure2.py`, `scripts/make_appendix_figures.py` | Figure 2, Figures A4 to A6 | Selina |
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

Parts of the code were drafted with AI assistance and then reviewed, tested and run by
the team. Each code file says so in a comment at its top.
