# AI attribution: parts of this file were drafted with AI assistance and then reviewed,
# tested and run by the team.
"""Appendix figures for the final LSTM. Owner: Selina.

Run after scripts/run_lstm_experiments.py:
    python scripts/make_appendix_figures.py

Writes to figures/:
    figureA4_loss_curves.png         training and validation loss of the final model (seed 0)
    figureA5_confusion_matrix.png    test-set confusion matrix of the final model (seed 0)
    figureA6_player_accuracy.png     test accuracy of each of the 33 held-out players (seed 0)
and results/lstm_final_history.csv (per-epoch losses of the final model).

The tuning script keeps only the scores of the variants, not their training curves, so this
script retrains the selected configuration (k = 10, feature set C, 2 layers, dropout 0.2,
seed 0) and checks that it reproduces the saved test accuracy before drawing the curves.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rps import data, evaluate, lstm  # noqa: E402
from run_hparam_search import BASE, VARIANTS  # noqa: E402

FIG, RES = "figures", "results"
MOVES = ["Rock", "Paper", "Scissors"]
BLUE, GRAY, INK = "#0071E3", "#A1A1A6", "#1D1D1F"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6E6E73", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": "#6E6E73", "ytick.color": "#6E6E73"})


def loss_curves(rounds, split, k, fs, settings, saved_acc):
    part = lambda w: rounds[rounds.game_id.map(split) == w]
    Xtr, ytr, _ = data.build_windows(part("train"), k, fs)
    Xva, yva, _ = data.build_windows(part("val"), k, fs)
    model, hist = lstm.train_lstm(Xtr, ytr, Xva, yva, seed=0, **settings)
    Xte, yte, _ = data.eligible_only(*data.build_windows(part("test"), k, fs))
    acc = evaluate.summarize(lstm.predict_proba(model, Xte), yte)["accuracy"]
    print(f"retrained test accuracy {acc:.4f}, saved {saved_acc:.4f}")
    assert abs(acc - saved_acc) < 0.005, "retrained model does not match the saved run"
    h = pd.DataFrame(hist)
    h.to_csv(os.path.join(RES, "lstm_final_history.csv"), index=False)

    # the epoch whose weights train_lstm kept: last improvement of more than 1e-4
    best, low = 0, float("inf")
    for i, v in enumerate(h.val_loss):
        if v < low - 1e-4:
            best, low = i, v
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.plot(h.epoch, h.train_loss, color=GRAY, lw=2, label="Training loss")
    ax.plot(h.epoch, h.val_loss, color=BLUE, lw=2, label="Validation loss")
    ax.axvline(h.epoch[best], color=INK, lw=1, ls="--")
    ax.annotate(f"kept: epoch {h.epoch[best]}", (h.epoch[best], h.val_loss.max()),
                xytext=(6, 0), textcoords="offset points", va="top", fontsize=10)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figureA4_loss_curves.png"), dpi=200)
    plt.close(fig)
    return h, best


def confusion(rows):
    pred = rows[["p_rock", "p_paper", "p_scissors"]].to_numpy().argmax(1)
    cm = pd.crosstab(rows.actual_move, pred).reindex(index=range(3), columns=range(3),
                                                     fill_value=0).to_numpy()
    pct = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{pct[i, j]:.0%}\n({cm[i, j]:,})", ha="center", va="center",
                    color="white" if pct[i, j] > 0.5 else INK, fontsize=10)
    ax.set_xticks(range(3), MOVES)
    ax.set_yticks(range(3), MOVES)
    ax.set_xlabel("Predicted move")
    ax.set_ylabel("Actual move")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figureA5_confusion_matrix.png"), dpi=200)
    plt.close(fig)
    return cm, pct


def player_accuracy(rows):
    pred = rows[["p_rock", "p_paper", "p_scissors"]].to_numpy().argmax(1)
    acc = (pred == rows.actual_move.to_numpy())
    per = pd.Series(acc).groupby(rows.game_id.to_numpy()).mean().sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.hist(per * 100, bins=np.arange(20, 105, 5), color=BLUE, edgecolor="white")
    ax.axvline(100 / 3, color=GRAY, ls="--", lw=1.5)
    ax.text(100 / 3 + 1, ax.get_ylim()[1] * 0.92, "chance 33.3%", color="#6E6E73", fontsize=10)
    ax.set_xlabel("Test accuracy of one player (%)")
    ax.set_ylabel("Number of players")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "figureA6_player_accuracy.png"), dpi=200)
    plt.close(fig)
    return per


def main():
    os.makedirs(FIG, exist_ok=True)
    summary = pd.read_csv(os.path.join(RES, "lstm_test_summary.csv"))
    s0 = summary[summary.seed == 0].iloc[0]
    name = s0.configuration
    settings = {**BASE, **VARIANTS[name][0]} if name in VARIANTS else dict(BASE)
    rounds, split = data.load_part1()
    h, best = loss_curves(rounds, split, int(s0.k), s0.feature_set, settings, s0.test_accuracy)

    test = pd.read_csv(os.path.join(RES, "lstm_test_rounds.csv"))
    rows = test[test.seed == 0].reset_index(drop=True)
    cm, pct = confusion(rows)
    per = player_accuracy(rows)

    print(f"epochs run {len(h)}, kept epoch {h.epoch[best]}")
    print("confusion (rows = actual R/P/S, cols = predicted):\n", cm)
    print("recall per move:", np.round(np.diag(pct), 3))
    print("predicted share:", np.round(cm.sum(0) / cm.sum(), 3))
    print(f"players {len(per)}, min {per.min():.3f}, median {per.median():.3f}, "
          f"max {per.max():.3f}, below 40%: {(per < 0.4).sum()}, above 80%: {(per > 0.8).sum()}")


if __name__ == "__main__":
    main()
