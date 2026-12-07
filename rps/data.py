# AI attribution: parts of this file were drafted with AI assistance and then reviewed,
# tested and run by the team.
"""Loading the Brockbank & Vul RPS data and turning it into LSTM training windows.

Owner: Selina (sequence building). The cleaning and the participant split are Zunaer's
(scripts/prepare_part1.py and participant_split.csv); `load_part1` reads them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MOVES = ["rock", "paper", "scissors"]
MOVE_TO_INT = {m: i for i, m in enumerate(MOVES)}
OUTCOMES = ["win", "tie", "loss"]          # from the human's point of view
OUTCOME_TO_INT = {o: i for i, o in enumerate(OUTCOMES)}
MISSING = -1                                # timeout ("none") or unknown

FEATURE_SETS = {
    "A": ("human",),                        # human moves only           -> 3 values
    "B": ("human", "bot"),                  # + bot moves                -> 6 values
    "C": ("human", "bot", "outcome"),       # + human outcome            -> 9 values
}


def beats(a: int, b: int) -> bool:
    """True if move a beats move b (rock 0 > scissors 2, paper 1 > rock 0, scissors 2 > paper 1)."""
    return (a - b) % 3 == 1


def outcome_of(a: int, b: int) -> int:
    """Outcome index for the player who played a against b."""
    if a == b:
        return OUTCOME_TO_INT["tie"]
    return OUTCOME_TO_INT["win"] if beats(a, b) else OUTCOME_TO_INT["loss"]


PART1_CLEANED = "part1_outputs/cleaned_rounds.csv"   # made by scripts/prepare_part1.py
PART1_SPLIT = "participant_split.csv"                # frozen split, committed by Zunaer


def load_part1(cleaned_path: str = PART1_CLEANED, split_path: str = PART1_SPLIT):
    """Zunaer's cleaned rounds and frozen participant split.

    Returns (rounds, split): rounds has one row per round with game_id, bot_strategy,
    round_index, human_move, bot_move, outcome (-1 = timeout) and eligible_target, the
    scoring mask shared by every model; split maps game_id -> 'train' / 'val' / 'test'.
    """
    rounds = pd.read_csv(cleaned_path)
    assignments = pd.read_csv(split_path)
    assert assignments.game_id.is_unique
    split = assignments.set_index("game_id")["split"].to_dict()
    joined = rounds.game_id.map(split)
    assert joined.notna().all(), "a game in cleaned_rounds.csv has no split assignment"
    assert (joined == rounds["split"]).all(), "split file and cleaned_rounds.csv disagree"
    counts = assignments.split.value_counts().to_dict()
    assert counts == {"train": 151, "val": 33, "test": 33}, counts
    cols = ["game_id", "bot_strategy", "round_index", "human_move", "bot_move", "outcome",
            "eligible_target"]
    rounds = rounds[cols].sort_values(["game_id", "round_index"]).reset_index(drop=True)
    rounds["eligible_target"] = rounds["eligible_target"].astype(bool)
    return rounds, split


def encode_round(human: int, bot: int, outcome: int, feature_set: str) -> np.ndarray:
    parts = []
    for name in FEATURE_SETS[feature_set]:
        v = np.zeros(3, dtype=np.float32)
        v[{"human": human, "bot": bot, "outcome": outcome}[name]] = 1.0
        parts.append(v)
    return np.concatenate(parts)


def feature_dim(feature_set: str) -> int:
    return 3 * len(FEATURE_SETS[feature_set])


def build_windows(rounds: pd.DataFrame, k: int, feature_set: str, min_round: int = 11):
    """Turn rounds into (X, y, meta) for next-move prediction.

    X[i] holds rounds t-k .. t-1 of one game, y[i] is the human move at round t.
    Rules that keep the comparison fair and leak-free:
      * only targets with t >= min_round are used, so every model and every k is scored
        on the same rounds (min_round = 11 allows k up to 10);
      * a window is dropped if the target or any round inside it is a timeout, so a
        window never joins two rounds that were not consecutive;
      * nothing after round t-1 is used.
    meta["eligible_target"] carries Zunaer's scoring mask (rounds >= 11 whose last 10
    rounds and target are all valid), so every k is scored on identical rounds.
    """
    assert min_round > k, "min_round must leave room for k rounds of history"
    d = feature_dim(feature_set)
    X, y, meta = [], [], []
    for game_id, g in rounds.groupby("game_id", sort=False):
        g = g.sort_values("round_index")
        h, b, o = g.human_move.to_numpy(), g.bot_move.to_numpy(), g.outcome.to_numpy()
        r = g.round_index.to_numpy()
        assert (np.diff(r) == 1).all(), f"rounds not consecutive in {game_id}"
        valid = (h != MISSING) & (b != MISSING) & (o != MISSING)
        enc = np.zeros((len(g), d), dtype=np.float32)
        for i in np.flatnonzero(valid):
            enc[i] = encode_round(h[i], b[i], o[i], feature_set)
        strategy = g.bot_strategy.iloc[0]
        elig = (g.eligible_target.to_numpy(bool) if "eligible_target" in g
                else np.ones(len(g), bool))
        for t in range(len(g)):
            if r[t] < min_round or not valid[t] or not valid[t - k:t].all():
                continue
            X.append(enc[t - k:t]); y.append(h[t])
            meta.append((game_id, strategy, int(r[t]), int(h[t - 1]), int(o[t - 1]),
                         bool(elig[t])))
    meta = pd.DataFrame(meta, columns=["game_id", "bot_strategy", "round_index",
                                       "prev_human_move", "prev_outcome", "eligible_target"])
    return np.stack(X), np.asarray(y, dtype=np.int64), meta


def eligible_only(X, y, meta):
    """Keep only the rows in the shared scoring cohort (eligible_target == True)."""
    keep = meta.eligible_target.to_numpy(bool)
    return X[keep], y[keep], meta[keep].reset_index(drop=True)
