"""Reviewer checks on the Bogazici (BOUN) long-term linkage: raw data, the attackers and protocols of bogazici.py.

C5  enrol-size   Is the lower Buffalo linkage explained by the amount of enrolled data (Buffalo: about 109 segments
                 per session; Bogazici: up to 400 per day)? Protocol enrol1 of bogazici.py (enrol on each user's first
                 recording day, probe every later day by gap bin), but each user's enrolment is cut to N valid segments
                 by a seeded random draw. Users with fewer than N keep all of them, so N >= 400 is the full enrolment
                 (identical to bogazici.py). The draws are nested (a user's N = 109 are part of any larger N) and change
                 with the seed. Probes, k = 25 and the probe draws are unchanged and identical for every N.
C8  common-days  enrol1 and enrol3 scored on exactly the same probes: every recording day after the user's third day
                 (day index >= 3, at least 10 valid segments), which both protocols can score. Both enrolments see the
                 same k = 25 probe segments in every repeat (same draws). Saves the rank of the true user per probe and
                 summarizes Top-1 (micro: over probe days) and Top-1 macro (mean over users of each user's Top-1) by
                 gap bin counted from day 1 and from day 3, plus all common probes together.

Attackers (as bogazici.py): neural encoder and SapiMouse FCN trained on the Findlater training users of the split
(seed); shrinkage LDA fitted on the Bogazici gallery. Chance 1/19. Gap bins: bogazici.GAP_BINS.

Inputs (caches, built by the data scripts): cache/bogazici/raw_segments.pkl (bogazici.raw_segments; its `app` column
is dropped on load and never read), cache/findlater/sequences.npz + sequence_meta.parquet (metric_attack.load),
cache/findlater/windows.pkl (privacy_utility.windows).

Outputs (results/phase4/; "_<tag>" after the part with --tag, "_smoke" before "_seed" with --smoke):
  bogazici_review_enrolsize_seed{N}.csv           columns of bogazici_seed{N}.csv + enrol_size (requested N),
                                                  enrol_mean, enrol_min (valid enrolment segments per user, as used)
  bogazici_review_commondays_probes_seed{N}.csv   one row per protocol x attacker x repeat x probe day: user, session,
                                                  probe_date, day_index (0 = first day), gap_day1, gap_day3,
                                                  bin_day1, bin_day3, segments (valid probe segments), rank, top1
  bogazici_review_commondays_summary_seed{N}.csv  columns of bogazici_seed{N}.csv + gap_from (day1 | day3 | any for
                                                  group "all") + top_user_share (largest share of one user's probes)

Usage (from the project folder):
  uv run python -I -W ignore scripts/bogazici_review.py enrol-size --seed N [--sizes 109 400]
  uv run python -I -W ignore scripts/bogazici_review.py common-days --seed N
  uv run python -I -W ignore scripts/bogazici_review.py all --seed N [--sizes 109 400]   (both; attackers trained once)
  --smoke: 6 Bogazici users, 60 segments a day, 40 Findlater training users, 1 epoch, 1 repeat, sizes 20 400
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

import metric_attack  # noqa: E402
from bogazici import GAP_BINS, K, REPEATS, bogazici_protocols, lda_scorer, raw_segments  # noqa: E402
from buffalo import features  # noqa: E402  (the segment features of bogazici.py, as a function)
from metric_attack import (EMBED, TRAIN_FRACTION, embed, link, load, neural_scorer,  # noqa: E402
                           split_users, summarize, train)
from prior_attackers import FcnScorer, diffs, train_fcn  # noqa: E402
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase4"
MIN_PROBE = 10                 # valid segments a probe day needs (bogazici.py)
SEED_SUBSET = 20261130         # salt of the enrolment subsets (combined with --seed)
FCN_EPOCHS = 30                # prior_attackers.train_fcn default, used by bogazici.py
SMOKE_USERS, SMOKE_PER_DAY, SMOKE_FINDLATER_USERS, SMOKE_SIZES = 6, 60, 40, [20, 400]


# ---------------------------------------------------------------- data and attackers (as bogazici.main)

def setup(seed: int, device: str, smoke: bool) -> tuple[pd.DataFrame, dict]:
    """Valid Bogazici segment rows and the three attackers: {name: gallery rows -> (users, scores_of)}."""
    moves, meta = raw_segments()
    meta = meta.drop(columns=["app"], errors="ignore").reset_index(drop=True)  # window titles: never read
    if smoke:
        users = sorted(meta.user.unique())[:SMOKE_USERS]
        keep = np.flatnonzero((meta.user.isin(users) & (meta.segment < SMOKE_PER_DAY)).to_numpy())
        moves = [moves[i] for i in keep]
        meta = meta.iloc[keep].reset_index(drop=True)
    print(f"bogazici: {meta.user.nunique()} users, {meta.session.nunique()} days, {len(meta)} segments", flush=True)

    # Attackers learn from Findlater training users only.
    fx, fl, fmeta = load("findlater")
    f_train = split_users(fmeta.user.unique(), TRAIN_FRACTION, seed)
    if smoke:
        f_train = set(sorted(f_train)[:SMOKE_FINDLATER_USERS])
    mask = fmeta.user.isin(f_train).to_numpy()
    saved = metric_attack.EPOCHS
    metric_attack.EPOCHS = 1 if smoke else saved
    try:
        neural = train(fx[mask], fl[mask], fmeta.user.to_numpy()[mask], device, seed)
    finally:
        metric_attack.EPOCHS = saved
    del fx, fl, fmeta
    f_raw, f_meta = windows()
    f_meta = f_meta.reset_index(drop=True)
    f_meta["user"] = f_meta["user"].astype(str)
    fcn = train_fcn(diffs(f_raw), f_meta, f_train, device, seed, epochs=1 if smoke else FCN_EPOCHS)
    del f_raw, f_meta

    x, length, ok = to_sequences(moves)
    z = np.zeros((len(moves), EMBED), dtype=np.float32)
    z[ok] = embed(neural, x[ok], length[ok], device)
    d = diffs(moves)
    feats, columns = features(moves, meta)
    valid = ok & feats[columns].notna().all(axis=1).to_numpy()
    rows = meta[valid]

    def fcn_scorer(gallery: pd.DataFrame):
        scorer = FcnScorer(fcn, d, gallery, device)
        return scorer.users, scorer

    attackers = {
        "neural": lambda g: neural_scorer(z, g),
        "fcn": fcn_scorer,
        "lda": lambda g: lda_scorer(feats, columns, g),
    }
    return rows, attackers


def out_path(part: str, seed: int, tag: str, smoke: bool) -> Path:
    return OUT / f"bogazici_review_{part}{'_' + tag if tag else ''}{'_smoke' if smoke else ''}_seed{seed}.csv"


def gap_bin(gap: float) -> str:
    for low, high, label in GAP_BINS:
        if low <= gap <= high:
            return label
    return "other"


# ---------------------------------------------------------------- C5: enrolment size

def enrol_size(rows: pd.DataFrame, attackers: dict, seed: int, sizes: list[int], repeats: int) -> pd.DataFrame:
    protocols = [p for p in bogazici_protocols(rows) if p[0] == "enrol1"]
    full = rows[protocols[0][2]]  # the enrol1 gallery mask is the same for every gap bin
    draw = np.random.default_rng([SEED_SUBSET, seed]).random(len(full))
    order = pd.Series(draw, index=full.index).groupby(full.user).rank(method="first")  # nested subsets
    bins = []
    for _protocol, group, _gallery, probe_mask in protocols:
        probes = rows[probe_mask].groupby("session").filter(lambda p: len(p) >= MIN_PROBE)
        if not probes.empty:
            bins.append((group, probes))
    records = []
    for size in sizes:
        gallery = full[order <= size]
        counts = gallery.user.value_counts()
        extra = {"enrol_size": size, "enrol_mean": float(counts.mean()), "enrol_min": int(counts.min())}
        for name, make in attackers.items():
            users, scores_of = make(gallery)
            for group, probes in bins:
                rng = np.random.default_rng(seed)  # as bogazici.py: same probe draws for every N and attacker
                for repeat in range(repeats):
                    result = link(scores_of, users, probes[probes.user.isin(set(users))], K, rng)
                    records.append(summarize(result, protocol="enrol1", group=group, attacker=name, repeat=repeat,
                                             chance=1 / len(users), seed=seed) | extra)
        print(f"  enrol N={size}: {extra['enrol_mean']:.0f} segments per user on average (min {extra['enrol_min']})",
              flush=True)
    frame = pd.DataFrame(records)
    view = frame.groupby(["enrol_size", "attacker", "group"]).top1.mean().unstack("group")
    print(f"== enrol-size, Top-1 (mean of {repeats} repeats)\n{view.round(3)}", flush=True)
    return frame


# ---------------------------------------------------------------- C8: enrol1 vs enrol3 on common probe days

def day_info(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per recording day (session): user, date, day index and gaps in days from day 1 and day 3."""
    days = rows.groupby("user").session_date.apply(lambda s: sorted(s.unique()))  # as bogazici_protocols
    info = rows.groupby("session").agg(user=("user", "first"), probe_date=("session_date", "first"),
                                       segments=("user", "size")).reset_index()
    info["day_index"] = [days[u].index(day) for u, day in zip(info.user, info.probe_date, strict=True)]
    date = pd.to_datetime(info.probe_date)
    first = info.user.map({u: pd.Timestamp(d[0]) for u, d in days.items()})
    third = info.user.map({u: pd.Timestamp(d[2]) if len(d) >= 3 else pd.NaT for u, d in days.items()})
    info["gap_day1"] = (date - first).dt.days
    info["gap_day3"] = (date - third).dt.days
    info["bin_day1"] = info.gap_day1.map(gap_bin)
    info["bin_day3"] = info.gap_day3.map(gap_bin)
    return info


def summary_row(result: pd.DataFrame, **labels: object) -> dict:
    share = float(result.user.value_counts(normalize=True).max())
    return summarize(result, **labels) | {"top_user_share": share}


def common_days(rows: pd.DataFrame, attackers: dict, seed: int, repeats: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    info = day_info(rows)
    common = info[(info.day_index >= 3) & (info.segments >= MIN_PROBE)]
    probes = rows[rows.session.isin(set(common.session))]
    day_index = rows.session.map(info.set_index("session").day_index).to_numpy()
    print(f"  common probes: {len(common)} days of {common.user.nunique()} users "
          f"(day index >= 3, >= {MIN_PROBE} valid segments)", flush=True)
    per_probe, summary = [], []
    for protocol, n_enrol in (("enrol1", 1), ("enrol3", 3)):
        gallery = rows[day_index < n_enrol]
        for name, make in attackers.items():
            users, scores_of = make(gallery)
            rng = np.random.default_rng(seed)  # same probe draws for both enrolments and every attacker
            for repeat in range(repeats):
                result = link(scores_of, users, probes[probes.user.isin(set(users))], K, rng)
                result = result.merge(common.drop(columns="user"), on="session", how="left")
                rest = {"attacker": name, "repeat": repeat, "chance": 1 / len(users), "seed": seed}
                # column order of bogazici.py: protocol, group, attacker, repeat, chance, seed, ...
                summary.append(summary_row(result, protocol=protocol, group="all", gap_from="any", **rest))
                for gap_from in ("day1", "day3"):
                    for _low, _high, label in GAP_BINS:
                        part = result[result[f"bin_{gap_from}"] == label]
                        if len(part):
                            summary.append(summary_row(part, protocol=protocol, group=label, gap_from=gap_from,
                                                       **rest))
                per_probe.append(result.drop(columns=["genuine", "impostor"]).assign(
                    top1=lambda r: (r["rank"] == 1).astype(int), protocol=protocol, **rest))
    head = ["seed", "protocol", "attacker", "repeat", "user", "session", "probe_date", "day_index", "gap_day1",
            "gap_day3", "bin_day1", "bin_day3", "segments", "rank", "top1", "chance"]
    probes_out = pd.concat(per_probe, ignore_index=True)[head].sort_values(
        ["protocol", "attacker", "repeat", "user", "day_index"]).reset_index(drop=True)
    summary_out = pd.DataFrame(summary)
    view = summary_out.groupby(["gap_from", "group", "attacker", "protocol"])[["top1", "top1_macro"]].mean()
    view = view.unstack("protocol")
    counts = summary_out[summary_out.repeat == 0].groupby(["gap_from", "group"])[["probes", "users"]].first()
    print(f"== common-days, Top-1 micro / macro (mean of {repeats} repeats)\n{view.round(3)}\n{counts}", flush=True)
    return probes_out, summary_out


# ---------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("part", choices=["enrol-size", "common-days", "all"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="enrolment segments per user (default 109; 400 = all); smoke default 20 400")
    parser.add_argument("--tag", default="", help="inserted into the output names (keeps earlier outputs)")
    parser.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch, 1 repeat (about 2 min)")
    args = parser.parse_args()
    sizes = sorted(set(args.sizes or (SMOKE_SIZES if args.smoke else [109])))
    if min(sizes) < 1:
        parser.error("--sizes must be positive")
    repeats = 1 if args.smoke else REPEATS
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.time()
    rows, attackers = setup(args.seed, device, args.smoke)
    print(f"attackers ready ({(time.time() - started) / 60:.1f} min)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    if args.part in ("enrol-size", "all"):
        frame = enrol_size(rows, attackers, args.seed, sizes, repeats)
        path = out_path("enrolsize", args.seed, args.tag, args.smoke)
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(ROOT)} ({(time.time() - started) / 60:.1f} min)", flush=True)
    if args.part in ("common-days", "all"):
        per_probe, summary = common_days(rows, attackers, args.seed, repeats)
        for part, frame in (("commondays_probes", per_probe), ("commondays_summary", summary)):
            path = out_path(part, args.seed, args.tag, args.smoke)
            frame.to_csv(path, index=False)
            print(f"wrote {path.relative_to(ROOT)}", flush=True)
        print(f"done ({(time.time() - started) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
