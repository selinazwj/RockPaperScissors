# AI attribution: parts of this file were drafted with AI assistance and then reviewed,
# tested and run by the team.
"""Build the 'Beat our bot' web demo in docs/ (served by GitHub Pages). Owner: Selina.

    python scripts/build_demo.py

Trains the 3-round LSTM from E1 (k = 3, feature set C, base settings, seed 0), so the bot
can start predicting from round 4, prints its validation and test scores, and writes its
weights into docs/index.html. The page runs the LSTM in the browser; no server is needed.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rps import data, evaluate, lstm  # noqa: E402
from run_hparam_search import BASE  # noqa: E402

K, FS, SEED = 3, "C", 0


def main():
    rounds, split = data.load_part1()
    part = lambda w: rounds[rounds.game_id.map(split) == w]
    tr = data.build_windows(part("train"), K, FS)
    va = data.build_windows(part("val"), K, FS)
    model, _ = lstm.train_lstm(tr[0], tr[1], va[0], va[1], seed=SEED, **BASE)
    for name, w in (("validation", va), ("test", data.build_windows(part("test"), K, FS))):
        X, y, _ = data.eligible_only(*w)
        s = evaluate.summarize(lstm.predict_proba(model, X), y)
        print(f"{name}: accuracy {s['accuracy']:.4f}, cross-entropy {s['cross_entropy']:.4f}")
    sd = model.state_dict()
    r = lambda t: np.round(t.numpy(), 5).tolist()
    weights = {"L": 1, "Wi0": r(sd["lstm.weight_ih_l0"]), "Wh0": r(sd["lstm.weight_hh_l0"]),
               "b0": r(sd["lstm.bias_ih_l0"] + sd["lstm.bias_hh_l0"]),
               "Wo": r(sd["out.weight"]), "bo": r(sd["out.bias"])}
    page = open("docs/template.html").read().replace(
        "__WEIGHTS__", json.dumps(weights, separators=(",", ":")))
    open("docs/index.html", "w").write(page)
    print("wrote docs/index.html")


if __name__ == "__main__":
    main()
