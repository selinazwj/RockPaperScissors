# Reproduce the DS340 project results

The [analysis notebook](DS340Final.ipynb) runs Parts 1–7 in order. The notebook is saved
with its outputs. To rerun it, open it in Colab and choose **Runtime → Run all**,
or use a clone of this repository in a fresh Python environment with Git on PATH:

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
| `part2_outputs` | Figure 1, Table 2, Figure A1, and supporting summaries |
| `part3_outputs` | Table 3 baselines, scored rounds, and test keys |
| `part4_outputs` | Figure A2, paired intervals, and the held-out blended Table 3 row |
| `part5_outputs` | Table 5, Figure 3, window pilots, and simulation logs |
| `part6_outputs` | Figure A3, head-to-head summary, and round logs |
| Part 7 (printed in the notebook) | LSTM vs three-round count model interval, post-switch Switcher reward |

The raw trial data and generated round logs are downloaded or generated at run
time. To retrain the LSTM, use step 3 of the [README](README.md#reproduce-everything).
The notebook evaluates the published prediction export and checkpoint, so
reproducing the report outputs does not require retraining.

## AI use

Parts of the notebook code were drafted with AI assistance.
