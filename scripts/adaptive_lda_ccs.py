"""Adaptive versions of the two feature-based attacker families (LDA, CCS 2011) under every defense.

The defense evaluation (adaptive_strong.py) re-trained the neural encoder and the SapiMouse FCN on
anonymized data. This script completes the "maximum over attacker families" claim by running the
other two families on the same anonymized Findlater data (166 held-out users per split, 5 splits).

  lda          shrinkage LDA on the 33 trajectory features of features.trial_features, computed on
               the anonymized movement resampled to 60 Hz. The LDA is fitted on the (anonymized)
               gallery, so it is adaptive by construction. The two click-timing features of the
               phase-0 attacker are left out because trajectory defenses do not touch them; the raw
               condition is re-run with the same 33 features for comparison.
  ccs2011_svm  per-user RBF-SVMs (Zheng et al., CCS 2011) on angle metrics of the anonymized events;
               background blocks, feature scaling and C/gamma tuning use anonymized training users.
  ccs2011_mcsvm  multi-class variant of the same (default; the per-user variant is opt-in, see --attackers).

Conditions: the strongest level of every defense in the manuscript's defense table (default list).
Extra conditions, run only when named in --conditions (never part of the default list): the combination
defenses (anonymize.combo: canonicalization keeping K sine terms, then downsampling; COMBOS index -> K, Hz)
  k4_down8 (combo 1: K = 4, 8 Hz)   k2_down8 (combo 2: K = 2, 8 Hz)
  k4_down4 (combo 3: K = 4, 4 Hz)   k2_down4 (combo 4: K = 2, 4 Hz)
combo draws no noise (canonical_dst and downsample ignore the generator), so like every non-RANDOM method
its features are computed once and reused for all splits.

Output: results/phase2/adaptive_lda_ccs.csv (one row per condition, seed, protocol, task, attacker,
repeat); --out picks another file in results/phase2 (the combination run uses adaptive_lda_ccs_combo.csv).
The run resumes: (condition, seed, attacker) already in the output file are skipped.
--smoke: end-to-end check on SMOKE_USERS random users, first seed only (default condition k2_down4), written
to results/phase2/<out stem>_smoke.csv (overwritten by each smoke run, no resume); about 1-2 minutes.

Usage: uv run python -I scripts/adaptive_lda_ccs.py [--seeds 1 2 3 4 5] [--conditions ...] [--out FILE] [--smoke]
  combination run:  ... --conditions k4_down8 k2_down8 k4_down4 k2_down4 --out adaptive_lda_ccs_combo.csv
  tolerance canonicalization (Phase 10 stage 2, 2026-12-05; names tol_e{se}_d{sd}_s{ss}, only when named):
    ... --seeds 6 7 8 9 10 --conditions k0 tol_e0_d0.2_s0.075 tol_e0_d0_s0.075 tol_e0_d0.3_s0 --out adaptive_lda_ccs_tol.csv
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from tqdm import tqdm  # noqa: E402

from anonymize import COMBOS, PRIOR, PRIOR_RANDOM, apply  # noqa: E402
from metric_attack import TRAIN_FRACTION, link, protocols, split_users, summarize  # noqa: E402
from prior_attackers import CcsMulticlassScorer, CcsScorer, angle_metrics, blocks_of, tune_svm  # noqa: E402
from privacy_utility import kinematics, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase2"
K, REPEATS, MIN_GALLERY = 25, 3, 5
CONDITIONS = {
    "raw": ("none", 0.0), "gauss16": ("gauss", 16.0), "jitter40": ("jitter", 40.0),
    "smooth400": ("smooth", 400.0), "uniform_clock": ("uniform_clock", 60.0),
    "blend075": ("canonical", 0.75), "events_kept": ("canonical_events", 1.0),
    "down8": ("downsample", 8.0), "down4": ("downsample", 4.0), "down2": ("downsample_low", 2.0),
    "down1": ("downsample_low", 1.0), "k4": ("canonical_dst", 4.0), "k2": ("canonical_dst", 2.0),
    "k1": ("canonical_dst", 1.0), "k0": ("canonical", 1.0),
    # attribute-inference defenses (2026-10-13): blur movement duration
    "warp02": ("time_warp", 0.2), "warp04": ("time_warp", 0.4), "quant250": ("duration_quant", 250.0),
    "quant500": ("duration_quant", 500.0), "ds4_warp02": ("ds4_time_warp", 0.2),
    "ds4_warp04": ("ds4_time_warp", 0.4), "ds4_quant250": ("ds4_duration_quant", 250.0),
    "ds4_quant500": ("ds4_duration_quant", 500.0),
}
# Combination defenses, selectable by name but not in the default list (k4_down8, k2_down8, k4_down4, k2_down4).
EXTRA = {f"k{terms}_down{hz:g}": ("combo", float(index)) for index, (terms, hz) in COMBOS.items()}
# Downsampling between 8 and 4 Hz (2026-12-01, mid-rate runs), also only when named: down7, down6.
EXTRA |= {"down7": ("downsample", 7.0), "down6": ("downsample", 6.0)}
EXTRA |= PRIOR  # published baselines (anonymize.PRIOR, 2026-12-05)
# Tolerance canonicalization points (Phase 10 stage 2, 2026-12-05), also only when named: tol_e{se}_d{sd}_s{ss}
# (tol_canon.tol_release; per-movement and per-session draws, re-drawn for every split seed as in tol_canon.py).
TOL = re.compile(r"tol_e([\d.]+)_d([\d.]+)_s([\d.]+)$")
RANDOM = {"gauss", "jitter", "time_warp", "ds4_time_warp"} | PRIOR_RANDOM  # anonymizers that draw noise: re-run per split seed
SMOKE_USERS, SMOKE_SEED = 40, 0  # --smoke: random subset of users (24 training / 16 held out)


class LdaScorer:
    def __init__(self, x: np.ndarray, gallery: pd.DataFrame) -> None:
        self.x = x
        self.model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
            x[gallery.index], gallery.user.to_numpy())
        self.users = list(self.model.classes_)

    def __call__(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.predict_log_proba(self.x[rows.index]).mean(0)


def standardized_features(moves: list, meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """33 trajectory features, standardized within task (population statistics, as in phase 0)."""
    feats = kinematics(moves, meta)
    cols = [c for c in feats.columns]
    ok = feats[cols].notna().all(axis=1).to_numpy()
    values = feats[cols].astype(float)
    for _task, part in values[ok].groupby(meta.task[ok]):
        mean, std = part.mean(), part.std().replace(0, 1)
        values.loc[part.index] = ((part - mean) / std).clip(-6, 6)
    return values.fillna(0).to_numpy(), ok


def link_ccs_batched(scorer: CcsMulticlassScorer, probes: pd.DataFrame, k: int,
                     rng: np.random.Generator) -> pd.DataFrame:
    """Same result as metric_attack.link for the multiclass CCS scorer, but with one decision_function
    call for all probe blocks (one call per probe made scoring ~25x slower than LDA)."""
    users = np.array(scorer.users)
    sessions, blocks, owner = [], [], []
    for session, part in probes.groupby("session"):
        rows = part if len(part) <= k else part.sample(k, random_state=int(rng.integers(1e9)))
        b = blocks_of(rows.index.to_numpy(), scorer.metrics, scorer.rng)
        sessions.append((session, part.user.iloc[0]))
        blocks.append(b)
        owner += [len(sessions) - 1] * len(b)
    stacked = np.vstack([b for b in blocks if len(b)]) if any(len(b) for b in blocks) else np.empty((0, 26))
    decision = scorer.model.decision_function(scorer.scaler.transform(stacked)) if len(stacked) else stacked
    owner = np.array(owner)
    out = []
    for i, (session, truth) in enumerate(sessions):
        score = decision[owner == i].mean(0) if (owner == i).any() else np.zeros(len(users))
        own = int(np.where(users == truth)[0][0])
        out.append({"session": session, "user": truth, "rank": int((score > score[own]).sum()) + 1,
                    "genuine": score[own], "impostor": np.delete(score, own)})
    return pd.DataFrame(out)


def evaluate(meta: pd.DataFrame, ok: np.ndarray, eval_users: set[str], scorers: dict, seed: int,
             label: dict) -> list[dict]:
    sub = meta[meta.user.isin(eval_users) & ok]
    records = []
    for protocol, group, gallery_mask, probe_mask in protocols("findlater", sub):
        gallery = sub[gallery_mask.loc[sub.index]]
        counts = gallery.user.value_counts()
        enrolled = set(counts[counts >= MIN_GALLERY].index)
        gallery = gallery[gallery.user.isin(enrolled)]
        probes = sub[probe_mask.loc[sub.index] & sub.user.isin(enrolled)]
        probes = probes.groupby("session").filter(lambda p: len(p) >= 5)
        for attacker, make in scorers.items():
            scorer = make(gallery)
            rng = np.random.default_rng(seed)
            for repeat in range(REPEATS):
                own = probes[probes.user.isin(set(scorer.users))]
                if isinstance(scorer, CcsMulticlassScorer):
                    result = link_ccs_batched(scorer, own, K, rng)
                else:
                    result = link(scorer, scorer.users, own, K, rng)
                records.append(summarize(result, protocol=protocol, group=group, attacker=attacker,
                                         repeat=repeat, chance=1 / len(scorer.users), seed=seed, **label))
    return records


def condition_name(name: str) -> str:
    if name in CONDITIONS or name in EXTRA or TOL.match(name):
        return name
    raise argparse.ArgumentTypeError(f"unknown condition {name!r} (CONDITIONS, EXTRA or tol_e{{se}}_d{{sd}}_s{{ss}})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    # default: every CONDITIONS entry (EXTRA only when named); with --smoke: k2_down4
    parser.add_argument("--conditions", nargs="+", type=condition_name, default=None,
                        help="names of CONDITIONS, EXTRA or tol_e{se}_d{sd}_s{ss}")
    # The per-user CCS SVMs are slow (one decision call per user and vote for every probe) and were weaker
    # than the multiclass variant on raw data in every protocol, so they are off by default.
    parser.add_argument("--attackers", nargs="+", default=["lda", "ccs2011_mcsvm"])
    parser.add_argument("--out", default="adaptive_lda_ccs.csv")
    parser.add_argument("--smoke", action="store_true",
                        help=f"{SMOKE_USERS} random users, first seed only, output <out stem>_smoke.csv")
    args = parser.parse_args()
    conditions = args.conditions or (["k2_down4"] if args.smoke else list(CONDITIONS))
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    path = OUT / args.out
    if args.smoke:
        users = np.random.default_rng(SMOKE_SEED).choice(np.sort(meta.user.unique()), SMOKE_USERS, replace=False)
        keep = np.flatnonzero(meta.user.isin(set(users)).to_numpy())
        raw, meta = [raw[i] for i in keep], meta.iloc[keep].reset_index(drop=True)
        args.seeds = args.seeds[:1]
        path = OUT / f"{Path(args.out).stem}_smoke.csv"
        print(f"smoke: {len(users)} users, {len(meta)} movements, seed {args.seeds[0]}, {conditions} -> {path}")
    records = pd.read_csv(path).to_dict("records") if path.exists() and not args.smoke else []
    done = {(r["condition"], r["seed"], r["attacker"]) for r in records}
    for name in conditions:
        tol = TOL.match(name)
        method, strength = ("tol", 0.0) if tol else (CONDITIONS | EXTRA)[name]
        cache = None
        for seed in args.seeds:
            todo = [a for a in args.attackers if (name, seed, a) not in done]
            if not todo:
                continue
            started = time.time()
            if cache is None or method in RANDOM or tol:
                rng = np.random.default_rng(seed)
                if tol:
                    from tol_canon import tol_release  # noqa: PLC0415
                    moves = tol_release(raw, meta.session.to_numpy(), *(float(v) for v in tol.groups()), seed=seed)
                else:
                    moves = raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in raw]
                x, ok = standardized_features(moves, meta)
                metrics = [angle_metrics(t, xx, yy) for t, xx, yy in tqdm(moves, desc=f"{name} angles", leave=False)]
                cache = (x, ok, metrics)
            x, ok, metrics = cache
            train_users = split_users(meta.user.unique(), TRAIN_FRACTION, seed)
            eval_users = set(meta.user.unique()) - train_users
            rng = np.random.default_rng(seed)
            background, owners = [], []
            for u in sorted(train_users):
                b = blocks_of(meta.index[meta.user == u].to_numpy(), metrics, rng, 40)
                background.append(b)
                owners += [u] * len(b)
            background, owners = np.vstack(background), np.array(owners)
            scaler = StandardScaler().fit(background)
            background = scaler.transform(background)
            params = tune_svm(background, owners, rng) if any(a.startswith("ccs") for a in todo) else {}
            scorers = {
                "lda": lambda g: LdaScorer(x, g),
                "ccs2011_svm": lambda g: CcsScorer(metrics, g, background, params, scaler, np.random.default_rng(seed)),
                "ccs2011_mcsvm": lambda g: CcsMulticlassScorer(metrics, g, params, scaler, np.random.default_rng(seed)),
            }
            scorers = {k: v for k, v in scorers.items() if k in todo}
            label = {"condition": name, "method": method, "strength": strength}
            records += evaluate(meta, ok, eval_users, scorers, seed, label)
            OUT.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).to_csv(path, index=False)
            frame = pd.DataFrame(records)
            last = frame[(frame.condition == name) & (frame.seed == seed)]
            summary = last.groupby(["protocol", "attacker"]).top1.mean().round(3).to_dict()
            print(f"{name} seed {seed} ({time.time() - started:.0f}s): {summary}", flush=True)


if __name__ == "__main__":
    main()
