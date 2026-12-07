# AI attribution: parts of this file were drafted with AI assistance and then reviewed,
# tested and run by the team.
"""Figure 2: LSTM validation accuracy by history length (E1). Owner: Selina.

Run after scripts/run_lstm_experiments.py:
    python scripts/make_figure2.py
Reads results/lstm_validation.csv and writes figures/figure2_history_length.png.
The first-order Markov line is its test accuracy from Table 3 (Zunaer's Part 3).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MARKOV_TEST = 40.23   # Table 3, first-order Markov, test accuracy (%)

val = pd.read_csv(os.path.join("results", "lstm_validation.csv"))
e1 = val[val.experiment == "E1"].groupby("k").val_accuracy.agg(["mean", "std"]) * 100

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(5, 3.4))
ax.errorbar(e1.index, e1["mean"], yerr=e1["std"], color="#2B6CB0", marker="o", lw=1.8,
            capsize=4, label="LSTM (feature set C)")
for k, m in e1["mean"].items():
    ax.annotate(f"{m:.1f}%", (k, m), xytext=(0, 9), textcoords="offset points",
                ha="center", fontsize=9)
ax.axhline(MARKOV_TEST, color="#888888", ls="--", lw=1.5, label="First-order Markov (test)")
ax.axhline(100 / 3, color="#BBBBBB", ls=":", lw=1.5, label="Random (33.3%)")
ax.set_xticks(list(e1.index))
ax.set_ylim(30, 75)
ax.set_xlim(2, 11)
ax.set_xlabel("History length k (rounds)")
ax.set_ylabel("Validation accuracy (%)")
ax.legend(frameon=False, fontsize=9, loc="center right")
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig(os.path.join("figures", "figure2_history_length.png"), dpi=200)
print(e1.round(2))
