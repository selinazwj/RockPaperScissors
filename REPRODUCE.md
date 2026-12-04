# Reproduce the DS340 project results

The [analysis notebook](DS340Final.ipynb) runs Parts 1–6 in order. Open it in
Colab and choose **Runtime → Run all**, or work from this branch in a fresh
Python environment with Git on PATH:

```sh
python -m pip install -r requirements.txt scikit-learn nbconvert ipykernel
python -m jupyter nbconvert --to notebook --execute DS340Final.ipynb --output DS340Final.executed.ipynb --ExecutePreprocessor.timeout=900
```

The notebook downloads the public trial data. Part 4 uses the final per-round
LSTM predictions from Selina's branch and checks every prediction against the
frozen cohort. Part 5 uses that branch's seed-0 checkpoint and shared agent
code. Both downloads require GitHub access. The analysis uses 217 participants
(151 train, 33 validation, 33 test) and 9,330 eligible test rounds per seed.

| Directory | Outputs |
| --- | --- |
| `part1_outputs` | Cleaned rounds, split manifest, Table 1 |
| `part2_outputs` | Figures 1–2, Table 3, and supporting summaries |
| `part3_outputs` | Table 4 baselines, scored rounds, and test keys |
| `part4_outputs` | Figure 4, paired intervals, and the held-out blended Table 4 row |
| `part5_outputs` | Table 7, Figure 5, window pilots, and simulation logs |
| `part6_outputs` | Figure 6, head-to-head summary, and round logs |

The raw trial data and generated round logs are downloaded or generated at run
time. To retrain the LSTM, use the training and tuning scripts on
[Selina's final branch](https://github.com/selinazwj/RockPaperScissors/tree/selina/lstm-and-agents).
The notebook evaluates the published prediction export and checkpoint, so
reproducing the report outputs does not require retraining.

## AI use

Parts of the notebook code were drafted with Codex.
