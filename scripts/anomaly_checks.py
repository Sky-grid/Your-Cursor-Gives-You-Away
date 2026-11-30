"""Cause analysis of two unexpected results of the overnight run (PHASE7_REPORT.md).

A (--part lda): duration quantization alone RAISES adaptive LDA linkage (49.6% -> 53.9% within task).
   Hypothesis: rounding durations up to multiples of q collapses each user's duration spread into one or
   two values while keeping differences between users, so duration (and speed) features become cleaner
   identity codes. Checks (Findlater, 5 splits):
     - LDA linkage with feature groups removed or kept alone: all 33, without duration, without duration
       and speed, duration only, speed only; raw vs quantization 250 / 500 ms
     - per-feature Fisher ratio (variance of user means / mean within-user variance), raw vs 500 ms

B (--part neural): session duration normalization RAISES adaptive neural linkage (82.2 -> 86.6 within,
   39.3 -> 51.9 cross). Hypotheses:
     H1 truncation: sequences are cut at 96 steps (1.6 s at 60 Hz); slow users' long movements are cut,
        and normalization shortens them so more of each movement is seen;
     H2 nuisance: a user's overall speed varies across tasks and blocks; removing it makes shapes easier
        to match across tasks.
   Conditions (adaptive neural attacker, 3 splits): raw; session_norm (lambda = 1); movement_fixed (every
   movement time-scaled to its task's median duration, removing duration entirely); raw and session_norm
   with 192 steps (no truncation); plus the raw-trained (static) model on session_norm data.
   Results are split by user speed tercile (raw mean log duration), with the share of truncated sequences.

Usage: uv run python -I scripts/anomaly_checks.py --part lda|neural
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import privacy_utility  # noqa: E402
import sequences  # noqa: E402
from adaptive_lda_ccs import LdaScorer, evaluate, standardized_features  # noqa: E402
from anonymize import apply  # noqa: E402
from attr_session_norm import released  # noqa: E402
from metric_attack import TRAIN_FRACTION, embed, link, neural_scorer, protocols, split_users, summarize, train  # noqa: E402
from privacy_utility import kinematics, to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase7"
DURATION = ["mt_ms", "log_mt"]
K = 25
SPEED = ["peak_speed", "mean_speed", "peak_accel", "peak_decel", "end_speed_sd"]


def part_lda(raw: list, meta: pd.DataFrame, seeds: list[int]) -> None:
    names = list(kinematics(raw[:200], meta.iloc[:200]).columns)
    groups = {"all": names, "no_duration": [c for c in names if c not in DURATION],
              "no_duration_speed": [c for c in names if c not in DURATION + SPEED],
              "duration_only": DURATION, "speed_only": SPEED}
    records, fisher = [], []
    for method, strength in (("none", 0.0), ("duration_quant", 250.0), ("duration_quant", 500.0)):
        rng = np.random.default_rng(0)
        moves = raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in raw]
        x, ok = standardized_features(moves, meta)
        frame = pd.DataFrame(x, columns=names)[ok].assign(user=meta.user[ok].to_numpy())
        means = frame.groupby("user")[names].mean()
        within = frame.groupby("user")[names].var().mean()
        for c in names:
            fisher.append({"method": method, "strength": strength, "feature": c,
                           "between_var": float(means[c].var()), "within_var": float(within[c]),
                           "fisher": float(means[c].var() / max(within[c], 1e-9))})
        for seed in seeds:
            train_users = split_users(meta.user.unique(), TRAIN_FRACTION, seed)
            eval_users = set(meta.user.unique()) - train_users
            for group, cols in groups.items():
                idx = [names.index(c) for c in cols]
                xs = x[:, idx]
                label = {"method": method, "strength": strength, "features": group}
                records += evaluate(meta, ok, eval_users, {"lda": lambda g, xs=xs: LdaScorer(xs, g)}, seed, label)
        pd.DataFrame(records).to_csv(OUT / "anomaly_lda.csv", index=False)
        pd.DataFrame(fisher).to_csv(OUT / "anomaly_fisher.csv", index=False)
        print(f"  {method} {strength:g} done", flush=True)
    frame = pd.DataFrame(records)
    print(frame.groupby(["features", "method", "strength", "protocol"]).top1.mean().unstack("protocol").round(3)
          .to_string())
    f = pd.DataFrame(fisher).pivot_table(index="feature", columns=["method", "strength"], values="fisher")
    print(f.round(3).sort_values(("none", 0.0), ascending=False).to_string())


def part_stretch(raw: list, meta: pd.DataFrame, seeds: list[int]) -> None:
    """Follow-up of part A: is the LDA gain a by-product of stretching movements before the fixed 60 Hz
    feature extraction? A constant stretch (no quantization) should then raise linkage too."""
    names = list(kinematics(raw[:200], meta.iloc[:200]).columns)
    angle = [c for c in names if c.startswith("angle_") or c == "turn_mean"]
    groups = {"all": names, "no_duration": [c for c in names if c not in DURATION], "angle_only": angle}
    conditions = [("none", 1.0), ("stretch", 1.5), ("stretch", 2.0), ("duration_quant", 500.0)]
    records = []
    for method, factor in conditions:
        if method == "stretch":
            moves = [(t[0] + (t - t[0]) * factor, x, y) for t, x, y in raw]
        elif method == "none":
            moves = raw
        else:
            moves = [apply(method, factor, t, x, y, np.random.default_rng(0)) for t, x, y in raw]
        x, ok = standardized_features(moves, meta)
        for seed in seeds:
            train_users = split_users(meta.user.unique(), TRAIN_FRACTION, seed)
            eval_users = set(meta.user.unique()) - train_users
            for group, cols in groups.items():
                xs = x[:, [names.index(c) for c in cols]]
                label = {"method": method, "strength": factor, "features": group}
                records += evaluate(meta, ok, eval_users, {"lda": lambda g, xs=xs: LdaScorer(xs, g)}, seed, label)
        pd.DataFrame(records).to_csv(OUT / "anomaly_stretch.csv", index=False)
        print(f"  {method} {factor:g} done", flush=True)
    frame = pd.DataFrame(records)
    print(frame.groupby(["features", "method", "strength", "protocol"]).top1.mean().unstack("protocol").round(3)
          .to_string())


def movement_fixed(raw: list, meta: pd.DataFrame) -> list:
    mt = np.array([t[-1] - t[0] for t, _x, _y in raw])
    target = pd.Series(mt).groupby(meta.task.to_numpy()).transform("median").to_numpy()
    return [(t[0] + (t - t[0]) * (d / max(t[-1] - t[0], 1.0)), x, y) for (t, x, y), d in zip(raw, target, strict=True)]


def set_steps(n: int) -> None:
    sequences.MAX_STEPS = n
    privacy_utility.MAX_STEPS = n


def per_probe(z: np.ndarray, sub: pd.DataFrame, eval_users: set, seed: int, tercile: pd.Series) -> list[dict]:
    rng = np.random.default_rng(seed)
    part = sub[sub.user.isin(eval_users)]
    out = []
    for protocol, _group, gallery_mask, probe_mask in protocols("findlater", part):
        gallery = part[gallery_mask.loc[part.index]]
        counts = gallery.user.value_counts()
        enrolled = set(counts[counts >= 5].index)
        gallery = gallery[gallery.user.isin(enrolled)]
        probes = part[probe_mask.loc[part.index] & part.user.isin(enrolled)]
        probes = probes.groupby("session").filter(lambda p: len(p) >= 5)
        users, scorer = neural_scorer(z, gallery)
        for _repeat in range(3):
            result = link(scorer, users, probes, K, rng)
            result["tercile"] = result.user.map(tercile)
            for t, piece in [("all", result), *result.groupby("tercile")]:
                out.append(summarize(piece, protocol=protocol.replace("findlater-", ""), tercile=t))
    return out


def part_neural(raw: list, meta: pd.DataFrame, seeds: list[int]) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log_mt = np.log(np.array([max(t[-1] - t[0], 1.0) for t, _x, _y in raw]))
    user_speed = pd.Series(log_mt).groupby(meta.user.to_numpy()).mean()
    tercile = pd.qcut(user_speed, 3, labels=["fast", "middle", "slow"]).astype(str)
    variants = {"raw": raw, "session_norm": released(raw, meta, "session_norm", 1.0),
                "movement_fixed": movement_fixed(raw, meta)}
    labels = meta.user.to_numpy()
    records = []
    for seed in seeds:
        train_users = split_users(meta.user.unique(), TRAIN_FRACTION, seed)
        eval_users = set(meta.user.unique()) - train_users
        is_train = meta.user.isin(train_users).to_numpy()
        static = None
        for steps in (96, 192):
            set_steps(steps)
            for name, moves in variants.items():
                if steps == 192 and name == "movement_fixed":
                    continue
                x, length, ok = to_sequences(moves)
                truncated = pd.Series(length[ok] >= steps).groupby(meta.user[ok].map(tercile).to_numpy()).mean()
                model = train(x[is_train & ok], length[is_train & ok], labels[is_train & ok], device, seed)
                if name == "raw" and steps == 96:
                    static = model
                sub = meta.loc[meta.index[ok]].reset_index(drop=True)
                attackers = {"adaptive": model}
                if name == "session_norm" and steps == 96:
                    attackers["static"] = static
                for mode, m in attackers.items():
                    z = embed(m, x[ok], length[ok], device)
                    for r in per_probe(z, sub, eval_users, seed, tercile):
                        records.append(r | {"variant": name, "steps": steps, "mode": mode, "seed": seed,
                                            "truncated": float(truncated.get(r["tercile"], np.mean(length[ok] >= steps)))})
                pd.DataFrame(records).to_csv(OUT / "anomaly_neural.csv", index=False)
                print(f"  seed {seed} steps {steps} {name} done; truncated {truncated.round(3).to_dict()}", flush=True)
    set_steps(96)
    frame = pd.DataFrame(records)
    print(frame.groupby(["variant", "steps", "mode", "protocol", "tercile"]).top1.mean().unstack("tercile").round(3)
          .to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["lda", "neural", "stretch"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "lda":
        part_lda(raw, meta, args.seeds or [1, 2, 3, 4, 5])
    elif args.part == "stretch":
        part_stretch(raw, meta, args.seeds or [1, 2, 3, 4, 5])
    else:
        part_neural(raw, meta, args.seeds or [1, 2, 3])


if __name__ == "__main__":
    main()
