"""Priority 2: stronger adaptive attacks against the top defenses (Findlater, held-out users).

Defenses (anonymize.py): none, canonical_dst K = 1, canonical alpha = 1 (K = 0),
downsample 4 Hz, and canonical_events alpha = 1 (event times kept; control).
Other conditions with --conditions method:strength (review 2026-11-30: canonical_dst 2,
downsample_low 2, canonical_events_pauses 50).

Attackers
  neural_static   our encoder trained on raw data (25 epochs)
  neural          our encoder re-trained on anonymized data (25 epochs)          adaptive
  neural_x2       same with twice the training budget (50 epochs)                adaptive
  fcn_static      SapiMouse FCN (official architecture) trained on raw data
  fcn             SapiMouse FCN re-trained on anonymized data                    adaptive
The FCN reads |dx|, |dy| of the released points in blocks of 128. If the released data are
sparser than 60 Hz (downsampling), the attacker first interpolates them to 60 Hz.
The test is per movement: median event interval > 1000/60 + 1 ms (downsample and downsample_low
alike). Methods in EVENT_DRIVEN release one point per input event at re-written times
(canonical_events_pauses); they are never sparse and are read as released, because their
evened-out intervals can pass the median test. canonical_events keeps the median test, as in
the original run (its times are the original ones).

Probe budget: k = 25 movements, and "all" (the whole probe session; for the cross-task protocol
both blocks of the held-out task are merged, about 55 movements).

Input:  cache/findlater/windows.pkl (privacy_utility.windows)
Output: results/phase2/adaptive_strong_seed{N}.csv           default conditions, no --tag
        results/phase2/adaptive_strong_{tag}_seed{N}.csv     with --tag (needed for other conditions;
                                                             an existing file is not overwritten
                                                             unless --overwrite)
        results/phase2/adaptive_strong[_{tag}]_smoke_seed{N}.csv  with --smoke
--smoke checks the pipeline only: 24 users, encoder 1 epoch (neural_x2: 2), FCN 1 epoch, k = 25
with one repeat, and the conditions given (default canonical_events_pauses 50). About 1-2 min.

Usage: uv run python -I scripts/adaptive_strong.py --seed N
       uv run python -I scripts/adaptive_strong.py --seed N --conditions canonical_dst:2 downsample_low:2 --tag strong2
       uv run python -I scripts/adaptive_strong.py --seed N --conditions canonical_events_pauses:50 --tag pauses
       uv run python -I scripts/adaptive_strong.py --smoke [--conditions ...]
Phase 10 stage 2 (2026-12-05): tolerance canonicalization points are named tol_e{se}_d{sd}_s{ss} in --conditions
(tol_canon.tol_release, drawn with the split seed as in tol_canon.py; recorded as method = the name, strength 0), and
--attackers runs only the named attackers (default: all five, as before), e.g. the adaptive FCN alone:
       uv run python -I scripts/adaptive_strong.py --seed 6 --conditions canonical:1 tol_e0_d0.3_s0 --attackers fcn --tag tolfcn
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

import metric_attack  # noqa: E402
from anonymize import METHODS, apply  # noqa: E402
from features import resample  # noqa: E402
from metric_attack import (TRAIN_FRACTION, embed, link, neural_scorer, protocols,  # noqa: E402
                           split_users, summarize)
from prior_attackers import FcnScorer, diffs, train_fcn  # noqa: E402
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase2"
DEFENSES = [("none", 0.0), ("canonical_dst", 1.0), ("canonical", 1.0), ("downsample", 4.0),
            ("canonical_events", 1.0)]
BUDGETS = [(25, 3), (10_000, 1)]  # (k, repeats); 10_000 = whole probe session
EVENT_DRIVEN = {"canonical_events_pauses"}  # one point per input event, times re-written: no interpolation
SMOKE_USERS = 24
SMOKE_BUDGETS = [(25, 1)]
SMOKE_CONDITIONS = [("canonical_events_pauses", 50.0)]
ATTACKERS = ["neural_static", "neural", "neural_x2", "fcn_static", "fcn"]
TOL = re.compile(r"tol_e([\d.]+)_d([\d.]+)_s([\d.]+)$")  # Phase 10 tolerance canonicalization (tol_canon.py)


def sparse(t: np.ndarray) -> bool:
    """Released movement sparser than 60 Hz: median event interval above 1000/60 + 1 ms."""
    return len(t) > 1 and np.median(np.diff(t)) > 1000 / 60 + 1


def for_fcn(moves: list) -> list:
    """Interpolate releases sparser than 60 Hz to 60 Hz (what an adaptive FCN attacker would do)."""
    out = []
    for t, x, y in moves:
        if sparse(t):
            t, x, y = resample(t, x, y, 60)
        out.append((t, x, y))
    return out


def condition(spec: str) -> tuple[str, float]:
    """'method:strength' -> (method, strength); 'none' or 'none:0' -> ('none', 0.0)."""
    method, _, strength = spec.partition(":")
    if method == "none":
        return "none", 0.0
    if TOL.match(spec):
        return spec, 0.0
    if method not in METHODS:
        raise argparse.ArgumentTypeError(f"unknown method {method!r} (anonymize.METHODS)")
    try:
        return method, float(strength)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{spec!r}: expected method:strength") from None


def train_neural(x, length, labels, mask, device, seed, epochs):
    saved = metric_attack.EPOCHS
    metric_attack.EPOCHS = epochs
    try:
        return metric_attack.train(x[mask], length[mask], labels[mask], device, seed)
    finally:
        metric_attack.EPOCHS = saved


def evaluate(scorer_for, meta: pd.DataFrame, eval_users: set[str], seed: int,
             budgets: list[tuple[int, int]] = BUDGETS) -> list[dict]:
    """scorer_for(gallery) -> (users, scores_of). Rows of `meta` index the released data."""
    sub = meta[meta.user.isin(eval_users)].copy()
    sub["merged"] = sub.user + "/" + sub.task
    records = []
    for protocol, group, gallery_mask, probe_mask in protocols("findlater", sub):
        gallery = sub[gallery_mask.loc[sub.index]]
        counts = gallery.user.value_counts()
        enrolled = set(counts[counts >= 5].index)
        gallery = gallery[gallery.user.isin(enrolled)]
        probes = sub[probe_mask.loc[sub.index] & sub.user.isin(enrolled)].copy()
        if protocol == "findlater-cross":
            probes["session"] = probes["merged"]  # both blocks of the held-out task
        probes = probes.groupby("session").filter(lambda p: len(p) >= 5)
        users, scores_of = scorer_for(gallery)
        probes = probes[probes.user.isin(set(users))]
        for k, repeats in budgets:
            rng = np.random.default_rng(seed)
            for repeat in range(repeats):
                records.append(summarize(link(scores_of, users, probes, k, rng), protocol=protocol,
                                         group=group, k=("all" if k >= 10_000 else k), repeat=repeat))
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--conditions", nargs="+", type=condition, default=None,
                        help="method:strength items (default: DEFENSES; with --smoke: "
                             "canonical_events_pauses:50)")
    parser.add_argument("--tag", default="", help="output adaptive_strong_{tag}_seed{N}.csv")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow a tagged run to replace an existing output file")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny end-to-end check (24 users, 1 epoch, k = 25); *_smoke_* output")
    parser.add_argument("--attackers", nargs="+", choices=ATTACKERS, default=ATTACKERS,
                        help="train and evaluate only these attackers (default: all; other than all needs --tag)")
    args = parser.parse_args()
    want = set(args.attackers)
    conditions = args.conditions or (SMOKE_CONDITIONS if args.smoke else DEFENSES)
    custom = bool(args.tag or args.smoke)
    if not custom and (conditions != DEFENSES or want != set(ATTACKERS)):
        parser.error("conditions or attackers other than the default need --tag "
                     "(the untagged output holds the original run)")
    stem = "adaptive_strong" + (f"_{args.tag}" if args.tag else "") + ("_smoke" if args.smoke else "")
    out_path = OUT / f"{stem}_seed{args.seed}.csv"
    if args.tag and not args.smoke and out_path.exists() and not args.overwrite:
        parser.error(f"{out_path} exists; choose another --tag (or pass --overwrite)")
    epochs = 1 if args.smoke else 25          # encoder; neural_x2 gets twice this
    fcn_epochs = 1 if args.smoke else 30      # train_fcn default
    budgets = SMOKE_BUDGETS if args.smoke else BUDGETS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    if args.smoke:
        keep = np.random.default_rng(args.seed).choice(np.sort(meta.user.unique()), SMOKE_USERS,
                                                       replace=False)
        rows = np.flatnonzero(meta.user.isin(set(keep)).to_numpy())
        raw = [raw[i] for i in rows]
        meta = meta.loc[rows].reset_index(drop=True)
        print(f"smoke: {SMOKE_USERS} users, {len(raw)} movements, conditions {conditions}", flush=True)
    train_users = split_users(meta.user.unique(), TRAIN_FRACTION, args.seed)
    eval_users = set(meta.user.unique()) - train_users
    is_train = meta.user.isin(train_users).to_numpy()
    labels = meta.user.to_numpy()

    rx, rl, rok = to_sequences(raw)
    has_none = ("none", 0.0) in conditions  # under "none" the adaptive attackers are the static ones
    static_neural = static_fcn = None
    if "neural_static" in want or (has_none and "neural" in want):
        static_neural = train_neural(rx, rl, labels, is_train & rok, device, args.seed, epochs)
    raw_fcn_moves = for_fcn(raw)
    if "fcn_static" in want or (has_none and "fcn" in want):
        static_fcn = train_fcn(diffs(raw_fcn_moves), meta, train_users, device, args.seed,
                               epochs=fcn_epochs)
    if custom:
        n_sparse = sum(bool(sparse(t)) for t, _x, _y in raw)
        print(f"  FCN input, raw: {n_sparse} of {len(raw)} movements interpolated to 60 Hz", flush=True)

    records = []
    for method, strength in conditions:
        started = time.time()
        rng = np.random.default_rng(args.seed)
        tol = TOL.match(method)
        if tol:
            from tol_canon import tol_release  # noqa: PLC0415
            moves = tol_release(raw, meta.session.to_numpy(), *(float(v) for v in tol.groups()), seed=args.seed)
        else:
            moves = raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in raw]
        x, length, ok = to_sequences(moves)
        index = np.flatnonzero(ok)
        seq_meta = meta.loc[index].reset_index(drop=True)  # row i <-> embedding i
        fcn_moves = moves if method in EVENT_DRIVEN else for_fcn(moves)
        d = diffs(fcn_moves)
        if custom:
            n_sparse = sum(bool(sparse(t)) for t, _x, _y in moves)
            note = (f"0 of {len(moves)} interpolated (event-driven; the median test would flag {n_sparse})"
                    if method in EVENT_DRIVEN else f"{n_sparse} of {len(moves)} interpolated to 60 Hz")
            print(f"  FCN input, {method} {strength:g}: {note}", flush=True)

        def neural(model):
            z = embed(model, x[ok], length[ok], device)
            return lambda g: neural_scorer(z, g)

        def fcn(model):
            def make(g):
                s = FcnScorer(model, d, g, device)
                return s.users, s
            return make

        attackers = {}

        def build(name, make):  # only the attackers asked for (--attackers); with all of them, as before
            if name in want:
                attackers[name] = make()

        build("neural_static", lambda: (neural(static_neural), seq_meta))
        build("fcn_static", lambda: (fcn(static_fcn), meta))
        if method == "none":
            build("neural", lambda: attackers.get("neural_static") or (neural(static_neural), seq_meta))
            build("fcn", lambda: attackers.get("fcn_static") or (fcn(static_fcn), meta))
            build("neural_x2", lambda: (neural(train_neural(x, length, labels, is_train & ok, device,
                                                            args.seed, 2 * epochs)), seq_meta))
        else:
            build("neural", lambda: (neural(train_neural(x, length, labels, is_train & ok, device,
                                                         args.seed, epochs)), seq_meta))
            build("neural_x2", lambda: (neural(train_neural(x, length, labels, is_train & ok, device,
                                                            args.seed, 2 * epochs)), seq_meta))
            build("fcn", lambda: (fcn(train_fcn(d, meta, train_users, device, args.seed,
                                                epochs=fcn_epochs)), meta))
        for name, (scorer_for, rows) in attackers.items():
            for r in evaluate(scorer_for, rows, eval_users, args.seed, budgets):
                records.append(r | {"method": method, "strength": strength, "attacker": name,
                                    "seed": args.seed})
        frame = pd.DataFrame(records)
        OUT.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out_path, index=False)
        this = frame[(frame.method == method) & (frame.strength == strength)]
        view = this.groupby(["attacker", "protocol", "k"]).top1.mean().unstack(["protocol", "k"])
        print(f"== {method} {strength} ({(time.time() - started) / 60:.1f} min)\n{view.round(3)}", flush=True)
    if custom:
        print(f"-> {out_path}", flush=True)


if __name__ == "__main__":
    main()
