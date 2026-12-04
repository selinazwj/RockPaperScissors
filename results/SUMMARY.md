# LSTM results (2026-12-01, Zunaer's cleaned data and frozen split)

Data: part1_outputs/cleaned_rounds.csv (from scripts/prepare_part1.py) and participant_split.csv,
151 train / 33 validation / 33 test players. Validation and test are scored only on
eligible_target rows (9,330 test rounds), the same cohort as every baseline.
Seeds 0, 1, 2. Base model: 1-layer LSTM, hidden 32, Adam lr 0.001, batch 256,
early stopping (patience 5) on validation cross-entropy, up to 50 epochs.

## E1 and E2 (validation, mean of 3 seeds)

| Experiment | k | Features | Val. accuracy | Val. cross-entropy |
|---|---|---|---|---|
| E1 | 3 | C | 66.7% | 0.720 |
| E1 | 5 | C | 68.3% | 0.680 |
| E1 | 10 | C | 70.5% | 0.644 |
| E2 | 10 | A (human only) | 70.1% | 0.686 |
| E2 | 10 | B (+ bot moves) | 70.4% | 0.645 |
| E2 | 10 | C (+ outcome) | 70.5% | 0.644 |

## Tuning at k = 10, feature set C (validation, mean of 3 seeds)

| Version | Change from base | Val. accuracy | Val. cross-entropy |
|---|---|---|---|
| base | 1 layer, hidden 32, lr 0.001 | 70.5% | 0.644 |
| v2 | hidden 64 | 70.6% | 0.642 |
| v3 | learning rate 0.003 | 70.6% | 0.643 |
| v4 | 2 layers + dropout 0.2 | 71.1% | 0.635 |

Selection rule: lowest mean validation cross-entropy, preferring the simplest model within one
standard error of the best. v4 is better than the others by more than one standard error,
so v4 is selected.

## E3 (test, selected model: k = 10, feature set C, 2 layers + dropout 0.2)

| Seed | Test accuracy | Test cross-entropy |
|---|---|---|
| 0 | 65.86% | 0.7220 |
| 1 | 65.93% | 0.7135 |
| 2 | 65.96% | 0.7192 |
| Mean +/- SD | 65.92% +/- 0.05 | 0.718 +/- 0.004 |

Test accuracy is below validation accuracy (71.1%) because the two sets are different groups
of 33 players; the test number is the one to report.

Files: lstm_test_rounds.csv (27,990 rows: 9,330 per seed; game_id, round_index, seed,
actual_move, p_rock, p_paper, p_scissors), lstm_test_summary.csv, lstm_validation.csv,
lstm_hparams.csv, lstm_history.csv, lstm_final.pt (seed 0 of the selected model; the
checkpoint stores k = 10 and feature set C).
