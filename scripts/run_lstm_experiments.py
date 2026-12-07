# AI attribution: parts of this file were drafted with AI assistance and then reviewed,
# tested and run by the team.
"""E1 (history length), E2 (feature set), tuning, model selection and E3 (test). Owner: Selina.

Needs Zunaer's Part 1 outputs:  python scripts/prepare_part1.py   (writes part1_outputs/)
Then:                            python scripts/run_lstm_experiments.py

Data: part1_outputs/cleaned_rounds.csv and the committed participant_split.csv
(151 train / 33 val / 33 test players). Training uses every valid window from round 11 on;
validation and test are scored only on eligible_target rows, so every history length,
feature set and baseline is scored on the same rounds (9,330 test rounds).

Selection: lowest mean validation cross-entropy over seeds 0-2, except that the simplest
configuration within one standard error of the best is preferred (one-standard-error rule).

Writes to results/:
    lstm_validation.csv    E1 and E2 runs (validation)                    -> E1 and E2 results in the text, Figure 2
    lstm_hparams.csv       tuning variants v2-v4 (validation)             -> Table 4
    lstm_history.csv       per-epoch losses of every run                  -> appendix loss curves
    lstm_test_rounds.csv   game_id, round_index, seed, actual_move, p_rock, p_paper, p_scissors
    lstm_test_summary.csv  test accuracy and cross-entropy for each seed  -> Table 3
    lstm_final.pt          selected model (seed 0) with its k and feature set, for the agents
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rps import data, evaluate, lstm  # noqa: E402
from run_hparam_search import BASE, search, train_and_score  # noqa: E402

SEEDS = (0, 1, 2)
TEST_ROUNDS_PER_SEED = 9330


def windows_for(rounds, split, k, fs, which):
    return data.build_windows(rounds[rounds.game_id.map(split) == which], k, fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 epochs, seed 0 only (pipeline check)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seeds = (0,) if args.quick else SEEDS
    base = dict(BASE, max_epochs=3) if args.quick else dict(BASE)

    rounds, split = data.load_part1()
    print({s: sum(v == s for v in split.values()) for s in ("train", "val", "test")})

    cache, models, runs, histories = {}, {}, [], []

    def windows(k, fs):
        if (k, fs) not in cache:
            cache[(k, fs)] = (windows_for(rounds, split, k, fs, "train"),
                              windows_for(rounds, split, k, fs, "val"))
        return cache[(k, fs)]

    def run(k, fs, experiment):
        for seed in seeds:
            model, row, hist = train_and_score(windows(k, fs), k, fs, base, seed)
            runs.append(dict(experiment=experiment, **row))
            histories.extend(dict(experiment=experiment, k=k, feature_set=fs, seed=seed, **h)
                             for h in hist)
            models[(f"k={k}, {fs}", seed)] = model
            print(runs[-1])

    for k in (3, 5, 10):                                   # E1: history length, feature set C
        run(k, "C", "E1")
    e1 = pd.DataFrame(runs)
    best_k = int(e1.groupby("k").val_cross_entropy.mean().idxmin())
    for fs in ("A", "B"):                                  # E2: feature sets at the best k
        run(best_k, fs, "E2")
    val = pd.DataFrame(runs)
    best_fs = val[val.k == best_k].groupby("feature_set").val_cross_entropy.mean().idxmin()
    val.to_csv(os.path.join(args.out, "lstm_validation.csv"), index=False)
    pd.DataFrame(histories).to_csv(os.path.join(args.out, "lstm_history.csv"), index=False)

    hp = search(rounds, split, best_k, best_fs, seeds, windows=windows(best_k, best_fs),
                keep_models=models)
    hp.to_csv(os.path.join(args.out, "lstm_hparams.csv"), index=False)

    # ---- select one configuration on validation (one-standard-error rule) ----
    base_name = f"k={best_k}, {best_fs}"
    cands = val[(val.k == best_k) & (val.feature_set == best_fs)].assign(variant=base_name, complexity=0)
    cands = pd.concat([cands, hp], ignore_index=True)
    agg = cands.groupby(["variant", "complexity"]).val_cross_entropy.agg(["mean", "std", "count"])
    agg["se"] = agg["std"].fillna(0) / np.sqrt(agg["count"])
    best = agg["mean"].idxmin()
    within = agg[agg["mean"] <= agg.loc[best, "mean"] + agg.loc[best, "se"]]
    chosen = within.sort_values(["complexity", "mean"]).index[0][0] if len(within) else best[0]
    print(agg.round(4).to_string())
    print(f"selected: {chosen} (k={best_k}, feature set {best_fs})")

    # ---- E3: score the selected models once on the test cohort ----
    Xte, yte, mte = data.eligible_only(*windows_for(rounds, split, best_k, best_fs, "test"))
    expected = rounds[(rounds.game_id.map(split) == "test") & rounds.eligible_target]
    exp_keys = set(zip(expected.game_id, expected.round_index))
    test_rows, summary = [], []
    for seed in seeds:
        p = lstm.predict_proba(models[(chosen, seed)], Xte)
        s = evaluate.summarize(p, yte)
        summary.append(dict(seed=seed, configuration=chosen, k=best_k, feature_set=best_fs,
                            n=s["n"], test_accuracy=s["accuracy"],
                            test_cross_entropy=s["cross_entropy"]))
        test_rows.append(pd.DataFrame({
            "game_id": mte.game_id, "round_index": mte.round_index, "seed": seed,
            "actual_move": yte, "p_rock": p[:, 0], "p_paper": p[:, 1], "p_scissors": p[:, 2]}))
    out = pd.concat(test_rows, ignore_index=True)

    # ---- checks requested by Zunaer ----
    for seed, g in out.groupby("seed"):
        keys = list(zip(g.game_id, g.round_index))
        assert len(g) == TEST_ROUNDS_PER_SEED or args.quick, (seed, len(g))
        assert len(set(keys)) == len(keys), f"duplicate keys for seed {seed}"
        assert set(keys) == exp_keys, f"seed {seed} keys differ from the eligible test rows"
    assert len(out) == len(exp_keys) * len(seeds)
    assert np.allclose(out[["p_rock", "p_paper", "p_scissors"]].sum(axis=1), 1, atol=1e-5)

    out.to_csv(os.path.join(args.out, "lstm_test_rounds.csv"), index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(os.path.join(args.out, "lstm_test_summary.csv"), index=False)
    final = models[(chosen, seeds[0])]
    lstm.save_model(final, os.path.join(args.out, "lstm_final.pt"), k=best_k,
                    feature_set=best_fs, seed=seeds[0], configuration=chosen)
    print(summ.to_string(index=False))
    print(json.dumps({"rows": len(out), "per_seed": len(exp_keys), "selected": chosen,
                      "k": best_k, "feature_set": best_fs}, indent=2))


if __name__ == "__main__":
    main()
