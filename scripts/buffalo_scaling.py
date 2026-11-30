"""How Buffalo linkage depends on the number of enrolled users N and the probe size k.

Buffalo has 148 users, DFL 21 and Bogazici 19, so their Top-1 values are not directly
comparable. Here the gallery is subsampled to N users (random draws) and the probe size is varied.
Raw data, attackers trained on Findlater training users (as in buffalo.py), protocol s1->s2 and
s1->s3. A probe is a chunk of 25 segments; k < 25 draws k segments from the chunk, k = 50 merges
two chunks of the same session.

Usage: uv run python -I scripts/buffalo_scaling.py --seed N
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

from adaptive_strong import for_fcn  # noqa: E402
from bogazici import lda_scorer  # noqa: E402
from buffalo import features, raw_segments  # noqa: E402
from metric_attack import TRAIN_FRACTION, embed, link, neural_scorer, split_users, summarize, train  # noqa: E402
from prior_attackers import FcnScorer, diffs, train_fcn  # noqa: E402
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase7"
SIZES = [10, 20, 50, 100, 148]
PROBE_K = [5, 10, 25, 50]
DRAWS = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    b_raw, b_meta = raw_segments()
    b_meta = b_meta.reset_index(drop=True)
    fl_raw, fl_meta = windows()
    fl_meta = fl_meta.reset_index(drop=True)
    fl_meta["user"] = fl_meta["user"].astype(str)
    train_users = split_users(fl_meta.user.unique(), TRAIN_FRACTION, args.seed)
    fx, fl, fok = to_sequences(fl_raw)
    mask = fl_meta.user.isin(train_users).to_numpy() & fok
    neural = train(fx[mask], fl[mask], fl_meta.user.to_numpy()[mask], device, args.seed)
    fcn = train_fcn(diffs(for_fcn(fl_raw)), fl_meta, train_users, device, args.seed)

    x, length, ok = to_sequences(b_raw)
    z = np.zeros((len(b_raw), 128), dtype=np.float32)
    z[ok] = embed(neural, x[ok], length[ok], device)
    d = diffs(for_fcn(b_raw))
    feats, columns = features(b_raw, b_meta)
    valid = ok & feats[columns].notna().all(axis=1).to_numpy()
    rows = b_meta[valid].copy()
    order = rows.groupby("session").cumcount()
    attackers = {
        "neural": lambda g: neural_scorer(z, g),
        "fcn": lambda g: (lambda s: (s.users, s))(FcnScorer(fcn, d, g, device)),
        "lda": lambda g: lda_scorer(feats, columns, g),
    }
    users_all = np.array(sorted(rows.user.unique()))
    rng = np.random.default_rng(args.seed)
    records = []
    for probe_idx, protocol in ((2, "s1->s2"), (3, "s1->s3")):
        for k in PROBE_K:
            chunk = 50 if k == 50 else 25
            probes = rows[rows.session_idx == probe_idx].copy()
            probes["session"] = probes.session + "#" + (order[probes.index] // chunk).astype(str)
            probes = probes.groupby("session").filter(lambda p: len(p) >= chunk)
            for n in SIZES:
                for draw in range(1 if n == len(users_all) else DRAWS):
                    chosen = set(rng.choice(users_all, size=n, replace=False))
                    gallery = rows[(rows.session_idx == 1) & rows.user.isin(chosen)]
                    for name, make in attackers.items():
                        if name != "neural" and k not in (25,) and n != 148:
                            continue  # k sweep and size sweep for all attackers only where it matters
                        users, scores_of = make(gallery)
                        result = link(scores_of, users, probes[probes.user.isin(set(users))], k, rng)
                        records.append(summarize(result, protocol=protocol, k=k, n=n, draw=draw, attacker=name,
                                                 chance=1 / len(users), seed=args.seed))
            print(f"  {protocol} k={k} done", flush=True)
    frame = pd.DataFrame(records)
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"buffalo_scaling_seed{args.seed}.csv", index=False)
    print(frame.groupby(["protocol", "attacker", "k", "n"]).top1.mean().unstack("n").round(3).to_string())


if __name__ == "__main__":
    main()
