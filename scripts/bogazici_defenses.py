"""Defenses on the Bogazici (BOUN) daily-use data with adaptive attackers (replication).

Same design as buffalo.py: neural and FCN are re-trained on anonymized Findlater training users,
LDA is fitted on the anonymized Bogazici gallery; gallery and probes are anonymized. Protocols are
those of bogazici.py (enrol on the first day or the first three days; probe later days by gap).

Usage: uv run python -I scripts/bogazici_defenses.py --seed N [--defenses ...] [--tag T]
Output: results/phase7/bogazici_<T>_seed<N>.csv (T defaults to "defenses", the first run).
Phase 10 stage 2 (2026-12-05): --defenses also takes tolerance-canonicalization points tol_e{se}_d{sd}_s{ss}
(tol_canon.tol_release with the split seed; recorded as method = the name, strength 0). Findlater sessions are its
blocks (as in tol_canon.py); a Bogazici session is one recording day (meta.session, the probe unit of the protocols).
An existing output file is no longer overwritten (choose another --tag), e.g.
       uv run python -I scripts/bogazici_defenses.py --seed 1 --defenses tol_e0_d0_s0.075 --tag tol
2026-12-06 (RUN_PROMPT_1206 run 3): --attackers picks the attackers (default neural fcn lda, the output of earlier
commands is unchanged) and adds the adaptive CCS 2011 multi-class SVM, ccs2011_mcsvm (buffalo.ccs_prepare: background,
scaling and tuning on the anonymized Findlater training users, SVM fitted on the Bogazici gallery), e.g.
       uv run python -I scripts/bogazici_defenses.py --seed 1 --defenses canonical:1 --attackers ccs2011_mcsvm --tag ccs
"""

import argparse
import re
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
from buffalo import ATTACKERS, DEFAULT_ATTACKERS, ccs_prepare, features  # noqa: E402
from metric_attack import TRAIN_FRACTION, embed, link, neural_scorer, split_users, summarize, train  # noqa: E402
from prior_attackers import FcnScorer, diffs, train_fcn  # noqa: E402
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase7"
TOL = re.compile(r"tol_e([\d.]+)_d([\d.]+)_s([\d.]+)$")  # Phase 10 tolerance canonicalization (tol_canon.py)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--defenses", nargs="+", default=["none:0"])
    parser.add_argument("--tag", default="defenses")
    parser.add_argument("--attackers", nargs="+", choices=ATTACKERS, default=list(DEFAULT_ATTACKERS),
                        help="attackers to run (default: neural fcn lda, as before 2026-12-06)")
    args = parser.parse_args()
    wanted = set(args.attackers)
    out_path = OUT / f"bogazici_{args.tag}_seed{args.seed}.csv"
    if out_path.exists():
        parser.error(f"{out_path.name} exists; choose another --tag")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    b_raw, b_meta = raw_segments()
    b_meta = b_meta.reset_index(drop=True)
    fl_raw, fl_meta = windows()
    fl_meta = fl_meta.reset_index(drop=True)
    fl_meta["user"] = fl_meta["user"].astype(str)
    train_users = split_users(fl_meta.user.unique(), TRAIN_FRACTION, args.seed)
    records = []
    for spec in args.defenses:
        method, _, value = spec.partition(":")
        tol = TOL.match(method)
        strength = 0.0 if tol else float(value)
        started = time.time()
        rng = np.random.default_rng(args.seed)
        if tol:
            from tol_canon import tol_release  # noqa: PLC0415
            params = [float(v) for v in tol.groups()]
            fl_moves = tol_release(fl_raw, fl_meta.session.to_numpy(), *params, seed=args.seed)
            b_moves = tol_release(b_raw, b_meta.session.to_numpy(), *params, seed=args.seed)
        else:
            fl_moves = fl_raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in fl_raw]
            b_moves = b_raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in b_raw]
        # only the attackers asked for are built (default: neural, FCN and LDA, as before 2026-12-06)
        x, length, ok = to_sequences(b_moves)
        attackers = {}
        if "neural" in wanted:
            fx, fl, fok = to_sequences(fl_moves)
            mask = fl_meta.user.isin(train_users).to_numpy() & fok
            neural = train(fx[mask], fl[mask], fl_meta.user.to_numpy()[mask], device, args.seed)
            z = np.zeros((len(b_moves), 128), dtype=np.float32)
            z[ok] = embed(neural, x[ok], length[ok], device)
            attackers["neural"] = lambda g, z=z: neural_scorer(z, g)
        if "fcn" in wanted:
            fcn = train_fcn(diffs(for_fcn(fl_moves)), fl_meta, train_users, device, args.seed)
            d = diffs(for_fcn(b_moves))
            attackers["fcn"] = lambda g, fcn=fcn, d=d: (lambda s: (s.users, s))(FcnScorer(fcn, d, g, device))
        feats, columns = features(b_moves, b_meta)
        valid = ok & feats[columns].notna().all(axis=1).to_numpy()
        rows = b_meta[valid]
        if "lda" in wanted:
            attackers["lda"] = lambda g, feats=feats, columns=columns: lda_scorer(feats, columns, g)
        if "ccs2011_mcsvm" in wanted:
            attackers["ccs2011_mcsvm"] = ccs_prepare(fl_moves, fl_meta, train_users, b_moves, args.seed)
        for protocol, group, gallery_mask, probe_mask in bogazici_protocols(rows):
            gallery = rows[gallery_mask]
            probes = rows[probe_mask].groupby("session").filter(lambda p: len(p) >= 10)
            if probes.empty:
                continue
            for name, make in attackers.items():
                users, scores_of = make(gallery)
                run_rng = np.random.default_rng(args.seed)
                for repeat in range(REPEATS):
                    own = probes[probes.user.isin(set(users))]
                    if name == "ccs2011_mcsvm":
                        result = scores_of(own, K, run_rng)
                    else:
                        result = link(scores_of, users, own, K, run_rng)
                    records.append(summarize(result, protocol=protocol, group=group, attacker=name, method=method,
                                             strength=strength, repeat=repeat, chance=1 / len(users), seed=args.seed))
        frame = pd.DataFrame(records)
        OUT.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out_path, index=False)
        view = frame[(frame.method == method) & (frame.protocol == "enrol1")].groupby(
            ["attacker", "group"]).top1.mean().unstack("group")
        print(f"== {method} {strength:g} seed {args.seed} ({(time.time() - started) / 60:.1f} min)\n{view.round(3)}",
              flush=True)


if __name__ == "__main__":
    main()
