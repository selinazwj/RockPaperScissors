# RockPaperScissors

DS340 final project (Selina Zhang, Zunaer Sharang): predicting human moves in
Rock-Paper-Scissors with simple baselines and an LSTM, and using the predictions in
adaptive agents. Data: Brockbank and Vul (2024),
https://github.com/erik-brockbank/hm_rps_public (downloaded automatically).

## Setup

```
pip install -r requirements.txt
python scripts/prepare_part1.py                   # Zunaer: writes part1_outputs/cleaned_rounds.csv
python tests/test_core.py                         # sanity checks, about 30 s
python scripts/run_lstm_experiments.py            # E1, E2, tuning, selection, E3 (about 8 min on CPU)
python scripts/run_agent_games.py --games 50      # agents vs simulated opponents
```

In Colab: `!git clone <this repo>`, `%cd RockPaperScissors`, then run the same commands.

## Layout and owners

| Path | What | Owner |
|---|---|---|
| `scripts/prepare_part1.py`, `participant_split.csv`, `table_1.csv` | Cleaning, frozen participant split, Table 1 | Zunaer |
| `rps/data.py` | Reads Part 1 outputs (`load_part1`), LSTM input windows (`build_windows`) | Selina |
| `rps/evaluate.py` | Accuracy, cross-entropy, per-round results, confusion matrix | Selina, shared |
| `rps/lstm.py` | LSTM model, training with early stopping | Selina |
| `rps/game.py` | `Agent` interface, expected-reward move choice, game loop | Selina |
| `rps/agents.py` | Random, static (LSTM) and blended agents | Selina |
| `rps/baselines.py` | Frequency and Markov predictors (to add) | Zunaer |
| `rps/opponents.py` | Simulated opponents and online-only agent (to add) | Zunaer |
| `scripts/run_lstm_experiments.py` | E1, E2, tuning, selection, E3 -> `results/` (see `results/SUMMARY.md`) | Selina |
| `scripts/run_hparam_search.py` | Tuning variants v2-v4 (also run by the script above) | Selina |
| `scripts/run_agent_games.py` | Agents vs opponents -> `results/` | Selina |

## Conventions (please follow so the pieces fit)

* Moves are ints: 0 = rock, 1 = paper, 2 = scissors. Outcomes: 0 = win, 1 = tie, 2 = loss,
  from the human's point of view. -1 marks a timeout.
* Every predictor returns an (N, 3) probability array on the rows of `meta` from
  `data.build_windows(...)`, so all models are scored on the same rounds (rounds 11 to 300,
  skipping windows that touch a timeout). Score with `rps.evaluate`.
* Every agent subclasses `rps.game.Agent` and implements `predict(history)` (probabilities
  of the opponent's next move), optionally `act(history)`, `update(my_move, opp_move)` and
  `reset()`. `history` is a list of `(my_move, opp_move)` for rounds already played.
  `play_game` makes both players choose before either sees the other's move.
* Choose settings on the validation split only; the test split is scored once.

## AI use

Parts of this code were drafted with AI assistance (Claude) and reviewed by the team.
