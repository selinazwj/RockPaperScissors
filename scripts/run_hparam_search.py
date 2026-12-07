# AI attribution: parts of this file were drafted with AI assistance and then reviewed,
# tested and run by the team.
"""Tuning around the best E1/E2 configuration. Owner: Selina.

Each variant changes one setting from the base model (hidden 32, 1 layer, dropout 0,
lr 0.001) and is scored on the validation cohort (eligible_target) only.
run_lstm_experiments.py calls `search`; run this file on its own to redo only the tuning:
    python scripts/run_hparam_search.py --k 10 --features C
Output: results/lstm_hparams.csv
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rps import data, evaluate, lstm  # noqa: E402

BASE = dict(hidden_size=32, num_layers=1, dropout=0.0, lr=1e-3)
VARIANTS = {   # name -> (change from BASE, complexity rank used to break near-ties)
    "v2: hidden 64": (dict(hidden_size=64), 2),
    "v3: learning rate 0.003": (dict(lr=3e-3), 1),
    "v4: 2 layers + dropout 0.2": (dict(num_layers=2, dropout=0.2), 3),
}


def train_and_score(windows, k, fs, settings, seed):
    (Xtr, ytr, _), (Xva, yva, mva) = windows
    model, hist = lstm.train_lstm(Xtr, ytr, Xva, yva, seed=seed, **settings)
    Xv, yv, _ = data.eligible_only(Xva, yva, mva)
    s = evaluate.summarize(lstm.predict_proba(model, Xv), yv)
    return model, dict(k=k, feature_set=fs, seed=seed, epochs=len(hist),
                       val_accuracy=s["accuracy"], val_cross_entropy=s["cross_entropy"],
                       n_val=s["n"], **settings), hist


def search(rounds, split, k, fs, seeds, windows=None, keep_models=None):
    if windows is None:
        part = lambda w: rounds[rounds.game_id.map(split) == w]
        windows = (data.build_windows(part("train"), k, fs), data.build_windows(part("val"), k, fs))
    rows = []
    for name, (change, rank) in VARIANTS.items():
        for seed in seeds:
            model, row, _ = train_and_score(windows, k, fs, {**BASE, **change}, seed)
            rows.append(dict(variant=name, complexity=rank, **row))
            if keep_models is not None:
                keep_models[(name, seed)] = model
            print(rows[-1])
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--features", default="C")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    rounds, split = data.load_part1()
    df = search(rounds, split, args.k, args.features, seeds=(0, 1, 2))
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "lstm_hparams.csv"), index=False)


if __name__ == "__main__":
    main()
