"""Defenses on the Bogazici (BOUN) daily-use data with adaptive attackers (replication).

Same design as buffalo.py: neural and FCN are re-trained on anonymized Findlater training users,
LDA is fitted on the anonymized Bogazici gallery; gallery and probes are anonymized. Protocols are
those of bogazici.py (enrol on the first day or the first three days; probe later days by gap).

Usage: uv run python -I scripts/bogazici_defenses.py --seed N [--defenses ...] [--tag T]
Output: results/phase7/bogazici_<T>_seed<N>.csv (T defaults to "defenses", the first run).
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from adaptive_strong import for_fcn  # noqa: E402
from anonymize import apply  # noqa: E402
from bogazici import K, REPEATS, bogazici_protocols, lda_scorer, raw_segments  # noqa: E402
from buffalo import features  # noqa: E402
from metric_attack import TRAIN_FRACTION, embed, link, neural_scorer, split_users, summarize, train  # noqa: E402
from prior_attackers import FcnScorer, diffs, train_fcn  # noqa: E402
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase7"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--defenses", nargs="+", default=["none:0"])
    parser.add_argument("--tag", default="defenses")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    b_raw, b_meta = raw_segments()
    b_meta = b_meta.reset_index(drop=True)
    fl_raw, fl_meta = windows()
    fl_meta = fl_meta.reset_index(drop=True)
    fl_meta["user"] = fl_meta["user"].astype(str)
    train_users = split_users(fl_meta.user.unique(), TRAIN_FRACTION, args.seed)
    records = []
    for spec in args.defenses:
        method, strength = spec.split(":")[0], float(spec.split(":")[1])
        started = time.time()
        rng = np.random.default_rng(args.seed)
        fl_moves = fl_raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in fl_raw]
        b_moves = b_raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in b_raw]
        fx, fl, fok = to_sequences(fl_moves)
        mask = fl_meta.user.isin(train_users).to_numpy() & fok
        neural = train(fx[mask], fl[mask], fl_meta.user.to_numpy()[mask], device, args.seed)
        fcn = train_fcn(diffs(for_fcn(fl_moves)), fl_meta, train_users, device, args.seed)
        x, length, ok = to_sequences(b_moves)
        z = np.zeros((len(b_moves), 128), dtype=np.float32)
        z[ok] = embed(neural, x[ok], length[ok], device)
        d = diffs(for_fcn(b_moves))
        feats, columns = features(b_moves, b_meta)
        valid = ok & feats[columns].notna().all(axis=1).to_numpy()
        rows = b_meta[valid]
        attackers = {
            "neural": lambda g: neural_scorer(z, g),
            "fcn": lambda g: (lambda s: (s.users, s))(FcnScorer(fcn, d, g, device)),
            "lda": lambda g: lda_scorer(feats, columns, g),
        }
        for protocol, group, gallery_mask, probe_mask in bogazici_protocols(rows):
            gallery = rows[gallery_mask]
            probes = rows[probe_mask].groupby("session").filter(lambda p: len(p) >= 10)
            if probes.empty:
                continue
            for name, make in attackers.items():
                users, scores_of = make(gallery)
                run_rng = np.random.default_rng(args.seed)
                for repeat in range(REPEATS):
                    result = link(scores_of, users, probes[probes.user.isin(set(users))], K, run_rng)
                    records.append(summarize(result, protocol=protocol, group=group, attacker=name, method=method,
                                             strength=strength, repeat=repeat, chance=1 / len(users), seed=args.seed))
        frame = pd.DataFrame(records)
        OUT.mkdir(parents=True, exist_ok=True)
        frame.to_csv(OUT / f"bogazici_{args.tag}_seed{args.seed}.csv", index=False)
        view = frame[(frame.method == method) & (frame.protocol == "enrol1")].groupby(
            ["attacker", "group"]).top1.mean().unstack("group")
        print(f"== {method} {strength:g} seed {args.seed} ({(time.time() - started) / 60:.1f} min)\n{view.round(3)}",
              flush=True)


if __name__ == "__main__":
    main()
