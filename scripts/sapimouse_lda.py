"""Adaptive shrinkage LDA on SapiMouse under the privacy_free.py defenses (is the neural-only SapiMouse risk a
lower bound?).

privacy_free.py measured the SapiMouse defenses with the neural encoder only. On Findlater the adaptive LDA was
the strongest attacker family under strong defenses (adaptive_lda_ccs.py), so this script adds that family on the
same SapiMouse users, user splits, conditions and probes.

  data       SapiMouse movement segments from privacy_free.sapimouse_segments (cache/sapimouse/raw_segments.pkl).
             Same loader, so the same users: session files without a date in the name (user77) are skipped.
  split      metric_attack.split_users(users, TRAIN_FRACTION = 0.6, seed); evaluation on the held-out users
             (48 of 119). The LDA needs no training users.
  release    every segment anonymized with anonymize.apply(method, strength) (gallery and probes). For methods
             that draw noise (RANDOM) the generator default_rng(seed) is first run over the Findlater windows, as
             in privacy_free.py, so the SapiMouse noise draws are the same; the default conditions draw none.
  features   free_features.describe on each anonymized segment (60 Hz motor features, direction sin/cos) plus
             the segment-type flags is_pc / is_dd, missing values set to the median, z-scored over all SapiMouse
             segments (linkage_free.prepare): the feature set of the Bogazici/Buffalo defense runs
             (buffalo.features).
  attacker   shrinkage LDA fitted on the anonymized 3-minute gallery of the held-out users (bogazici.lda_scorer);
             adaptive by construction, since it only ever sees released data.
  protocol   as privacy_free.py: enrol on the 3-minute session, probe the 1-minute session (sessions with
             >= 10 segments), k = K = 25 segments, REPEATS = 3 with one default_rng(seed) generator. The segments
             are those privacy_free.py kept for the condition (privacy_utility.to_sequences ok-mask), so gallery,
             probe sessions and the random probe draws are the same as in its neural runs.

Conditions: privacy_free.CONFIGS by default (none, downsample 8 and 4 Hz, canonical 1.0 = K = 0, canonical_events
1.0); --conditions takes other method:strength specs (e.g. canonical_dst:2 combo:4).

Output: results/phase2/privacy_free_lda_sapimouse.csv (or --out), one row per (method, strength, seed):
attacker = lda; top1, top5, top1_macro, eer (means over the 3 repeats); chance, users, probes (per repeat);
segments (kept segments of all users); no_features (segments whose describe failed, median-imputed).
Rows already in the file are skipped (resume).
--smoke: SMOKE_USERS random users, first seed, none:0 and downsample:4 unless --conditions is given, written to
results/phase2/<out stem>_smoke.csv (overwritten by each smoke run, no resume); under a minute after the data load.

Usage: uv run python -I scripts/sapimouse_lda.py [--seeds 1 2 3] [--conditions none:0 ...] [--out FILE] [--smoke]
2026-12-05 (Phase 10 gaps): --conditions also takes tolerance-canonicalization names tol_e{se}_d{sd}_s{ss}; the release
is tol_canon.tol_release(SapiMouse segments, sessions, seed = split), the SapiMouse release of privacy_free.py
--conditions (a session is one recording file). It is redrawn per seed.
       uv run python -I scripts/sapimouse_lda.py --conditions downsample_low:2 combo:1 tol_e0_d0_s0.075 \
           --out privacy_free_lda_sapimouse_p10.csv
"""

import argparse
import functools
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from anonymize import METHODS, apply  # noqa: E402
from bogazici import lda_scorer  # noqa: E402
from free_features import describe  # noqa: E402
from linkage_free import prepare as prepare_segments  # noqa: E402
from metric_attack import TRAIN_FRACTION, link, split_users, summarize  # noqa: E402
from privacy_free import CONFIGS, K, REPEATS, sapimouse_segments  # noqa: E402
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase2"
RANDOM = {"gauss", "jitter", "time_warp", "ds4_time_warp"}  # anonymizers that draw noise (adaptive_lda_ccs.RANDOM)
MIN_PROBE = 10  # probe sessions need at least 10 segments, as in privacy_free.py
SMOKE_USERS, SMOKE_SEED = 30, 0
TOL = re.compile(r"tol_e([\d.]+)_d([\d.]+)_s([\d.]+)$")  # Phase 10 tolerance canonicalization (tol_canon.py)


@functools.cache
def findlater_windows() -> list:
    return windows()[0]


def release(method: str, strength: float, seed: int, s_raw: list, sessions: np.ndarray | None = None) -> list:
    """The SapiMouse segments exactly as privacy_free.py released them for this condition and seed."""
    if method == "none":
        return s_raw
    tol = TOL.match(method)
    if tol:  # privacy_free.py draws the SapiMouse release with its own tol_release(seed) generator
        from tol_canon import tol_release  # noqa: PLC0415
        return tol_release(s_raw, sessions, *(float(v) for v in tol.groups()), seed=seed)
    rng = np.random.default_rng(seed)
    if method in RANDOM:  # privacy_free.py anonymizes the Findlater windows first with the same generator
        for t, x, y in findlater_windows():
            apply(method, strength, t, x, y, rng)
    return [apply(method, strength, t, x, y, rng) for t, x, y in s_raw]


def features(moves: list, meta: pd.DataFrame) -> tuple[pd.DataFrame, list[str], int]:
    """Segment features as in buffalo.features (Bogazici/Buffalo defense runs); SapiMouse has no session_date."""
    rows = [describe(t, x, y) or {} for t, x, y in moves]
    feats = pd.DataFrame(rows).assign(user=meta.user.to_numpy(), session=meta.session.to_numpy(),
                                      segment=meta.segment.to_numpy(), session_kind=meta.session_kind.to_numpy())
    feats["is_pc"] = (meta.kind.to_numpy() == "PC").astype(float)
    feats["is_dd"] = (meta.kind.to_numpy() == "DD").astype(float)
    feats, columns = prepare_segments(feats)
    return feats, columns, sum(not r for r in rows)


def neural_reference(method: str, strength: float, seed: int) -> str:
    path = OUT / f"privacy_free_sapimouse_seed{seed}.csv"
    if not path.exists():
        return ""
    ref = pd.read_csv(path)
    hit = ref[(ref.method == method) & np.isclose(ref.strength, strength)]
    return f"  (neural adaptive top1 {hit.adaptive_top1.iloc[0]:.3f})" if len(hit) else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="method:strength specs (default: privacy_free.CONFIGS)")
    parser.add_argument("--out", default="privacy_free_lda_sapimouse.csv")
    parser.add_argument("--smoke", action="store_true",
                        help=f"{SMOKE_USERS} random users, first seed only, output <out stem>_smoke.csv")
    args = parser.parse_args()
    default = ["none:0", "downsample:4"] if args.smoke else [f"{m}:{s:g}" for m, s in CONFIGS]
    specs = []
    for spec in args.conditions or default:
        if TOL.match(spec):
            specs.append((spec, 0.0))
            continue
        method, _, strength = spec.partition(":")
        if (method != "none" and method not in METHODS) or not strength:
            parser.error(f"bad condition {spec!r}: use method:strength with a method of anonymize.METHODS or none")
        specs.append((method, float(strength)))

    s_raw, s_meta = sapimouse_segments()
    s_meta = s_meta.reset_index(drop=True)
    path = OUT / args.out
    if args.smoke:
        users = np.random.default_rng(SMOKE_SEED).choice(np.sort(s_meta.user.unique()), SMOKE_USERS, replace=False)
        keep = np.flatnonzero(s_meta.user.isin(set(users)).to_numpy())
        s_raw, s_meta = [s_raw[i] for i in keep], s_meta.iloc[keep].reset_index(drop=True)
        args.seeds = args.seeds[:1]
        path = OUT / f"{Path(args.out).stem}_smoke.csv"
    print(f"sapimouse: {s_meta.user.nunique()} users, {len(s_meta)} segments; seeds {args.seeds}; "
          f"conditions {specs} -> {path}", flush=True)
    records = pd.read_csv(path).to_dict("records") if path.exists() and not args.smoke else []
    done = {(r["method"], float(r["strength"]), int(r["seed"])) for r in records}

    for method, strength in specs:
        cache = None
        for seed in args.seeds:
            if (method, strength, seed) in done:
                continue
            started = time.time()
            if cache is None or method in RANDOM or TOL.match(method):
                moves = release(method, strength, seed, s_raw, s_meta.session.to_numpy())
                ok = to_sequences(moves)[2]  # the segments privacy_free.py kept (neural input defined)
                feats, columns, missing = features(moves, s_meta)
                valid = ok & feats[columns].notna().all(axis=1).to_numpy()
                cache = (feats, columns, missing, valid)
            feats, columns, missing, valid = cache
            train_users = split_users(s_meta.user.unique(), TRAIN_FRACTION, seed)
            part = s_meta[valid & ~s_meta.user.isin(train_users).to_numpy()]
            gallery = part[part.session_kind == "3min"]
            users, scores_of = lda_scorer(feats, columns, gallery)
            probes = part[part.session_kind == "1min"].groupby("session").filter(lambda p: len(p) >= MIN_PROBE)
            probes = probes[probes.user.isin(set(users))]
            rng = np.random.default_rng(seed)
            runs = [summarize(link(scores_of, users, probes, K, rng)) for _ in range(REPEATS)]
            record = {"method": method, "strength": strength, "seed": seed, "attacker": "lda",
                      **{m: float(np.mean([r[m] for r in runs])) for m in ("top1", "top5", "top1_macro", "eer")},
                      "chance": 1 / len(users), "users": len(users), "probes": runs[0]["probes"],
                      "segments": int(valid.sum()), "no_features": missing}
            records.append(record)
            OUT.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).to_csv(path, index=False)
            reference = "" if args.smoke else neural_reference(method, strength, seed)
            print(f"{method} {strength:g} seed {seed} ({time.time() - started:.0f}s): lda top1 {record['top1']:.3f} "
                  f"top5 {record['top5']:.3f} eer {record['eer']:.3f}, {record['users']} users, "
                  f"{record['probes']} probes, {missing} segments without features{reference}", flush=True)


if __name__ == "__main__":
    main()
