"""Review checks of the hand-crafted LDA attacker (review items C3 and C2a).

Inputs: cache/findlater/windows.pkl (privacy_utility.windows) and cache/bogazici/raw_segments.pkl
(bogazici.raw_segments; only user, session, session_date, segment and kind are kept from its meta). For the printed
reproduction check: results/phase2/adaptive_lda_ccs.csv, results/phase4/bogazici_seed*.csv,
results/phase7/bogazici_defenses*_seed*.csv.

Subcommands
  groups     C3  LDA feature-group ablation on DEFENDED data. Reviewer: "the strongest attacker under strong defenses
                 is LDA because the defenses preserve duration, end points and direction by design" (never tested).
                 Conditions (names and (method, strength) from adaptive_lda_ccs.CONDITIONS):
                   raw (none 0), k0 (canonical 1.0 = K = 0), down1 (downsample_low 1.0 = 1 Hz),
                   down4 (downsample 4.0 = 4 Hz).
                 All four are deterministic (no noise draw), so features are computed once per condition and only
                 the user split / probe sampling changes with the seed.
                 Findlater: the LDA protocol of adaptive_lda_ccs.py. 33 trajectory features (features.trial_features
                   on the movement resampled to 60 Hz, z-scored within task), shrinkage LDA fitted on the anonymized
                   gallery of the held-out users of each split (adaptive by construction), within-task (block 0 ->
                   block 1) and cross-task (other tasks -> task) protocols, k = 25 probe movements, 3 repeats,
                   5 user splits (seeds 1-5). The "all" rows reproduce the LDA rows of
                   results/phase2/adaptive_lda_ccs.csv (printed next to the pivot as a check).
                 Bogazici: the LDA protocol of bogazici_defenses.py. Free-use features (buffalo.features =
                   free_features.describe: the 33 features computed with the segment's own start, end and length,
                   + dir_sin/dir_cos, + segment type is_pc/is_dd; linkage_free.prepare z-scoring), shrinkage LDA
                   fitted on the anonymized gallery (enrol1: every user's first recording day, 19 users), probes =
                   each later day with >= 10 segments, k = 25, 3 repeats, seeds 1-5 (no user split on Bogazici: the
                   seed changes the probe sampling only). Movements kept as in bogazici_defenses.py (60 Hz sequence
                   encodable). All four enrol1 gap bins are written; the pivot shows 1-3 days and >14 days. The "all"
                   rows reproduce the LDA rows of results/phase4/bogazici_seed*.csv (raw) and
                   results/phase7/bogazici_defenses*_seed*.csv (printed as a check).

                 Feature groups (duration, speed, endpoint, shape [, segment type] partition the feature set; the
                 script asserts this):
                   Findlater (33)
                     all          all 33
                     duration     mt_ms, log_mt
                     speed        peak_speed, mean_speed (task amplitudes / s), peak_accel, peak_decel (/ peak speed),
                                  end_speed_sd
                     endpoint     overshoot, mean_lateral, max_lateral. Measured on the task axis (task start ->
                                  target centre, in task amplitudes): under K = 0 the path is a straight line, so they
                                  reduce to the offset of the end point (and start point) from the task axis; on raw
                                  data max_lateral also carries path curvature. Findlater has NO direction feature:
                                  the features are task-normalized (progress along / across the task axis), and a
                                  movement's direction is set by the task, not by the user.
                     shape        path_eff, t_peak, n_submoves, pause_frac, turn_mean, prof_0..prof_9 (normalized
                                  speed profile), angle_0..angle_7 (turning-angle histogram)                      [23]
                     no_duration  all but duration                                                                [31]
                     dur_speed_endpoint  duration + speed + endpoint: what the strong defenses keep by design     [10]
                   Bogazici (37)
                     all          all 37 (as in bogazici_defenses.py)
                     duration     mt_ms, log_mt
                     speed        same 5 columns; distances are in units of the segment's own straight-line length,
                                  so speeds do not carry the distance
                     endpoint     dir_sin, dir_cos (direction of the start -> end chord). No feature encodes where a
                                  segment ends: its own end points define the axis
                     shape        the Findlater shape columns + overshoot, mean_lateral, max_lateral (measured from
                                  the segment's own chord, so they are path-shape features here)                  [26]
                     segment type is_pc, is_dd: only in all and no_duration
                     no_duration  all but duration                                                                [35]
                     dur_speed_endpoint  duration + speed + endpoint (direction)                                   [9]

  intervals  C2a Timing-only attacker: does the timestamp leak come from pauses or from the device reporting rate?
                 Findlater raw movement windows (privacy_utility.windows: mousemove events from start-area activation
                 to the task's end event, duplicate timestamps already dropped), i.e. the event times every other
                 attacker starts from. Per movement, over its positive inter-event intervals (zero intervals ignored):
                   rate   rate_median_ms, rate_iqr_ms: median and interquartile range of the intervals <= 50 ms
                          (missing when there is none: set to the task mean after z-scoring)
                   pause  pause_count: number of intervals > 50 ms; pause_mean_ms: their mean length (0 when there is
                          none); pause_time_frac: their summed length / movement duration (last - first event time)
                 50 ms is our threshold choice (about 3x the slowest regular event interval, 4-17 ms by device,
                 features.py). Features are z-scored within task and clipped at +-6 SD, like the trajectory features.
                 Feature sets: rate (2), pause (3), rate_pause (5), traj33 (the 33 trajectory features of the raw
                 data, reference; same numbers as the raw "all" rows of groups). Same LDA linkage as groups/Findlater
                 (within and cross task, 5 splits, k = 25, 3 repeats) on the same movements (the trajectory-feature
                 mask) with the same probe draws. Under the "events kept" release (canonical_events 1.0) the event
                 times are the original ones, so these numbers are also what a timing-only attacker gets from that
                 release.

Outputs (results/review/; one row per condition or feature set, seed, protocol, group, repeat; Top-1/Top-5/EER as in
metric_attack.summarize):
  groups     lda_groups_findlater.csv, lda_groups_bogazici.csv, lda_groups_definitions.csv
  intervals  interval_attacker.csv, interval_attacker_definitions.csv
             --pause-ms T (default 50; D5 sensitivity 2026-12-01: 100) sets the pause threshold; with T != 50 the
             outputs are interval_attacker_p{T}.csv and interval_attacker_definitions_p{T}.csv
  --smoke    the same names with "_smoke" (tiny subset: 30 Findlater users, 6 Bogazici users with <= 60 segments per
             day, seed 1; about 1 min per subcommand). A smoke run starts fresh; a full run resumes: (condition or
             feature set, seed) pairs already in its CSV are skipped, so earlier rows are never overwritten.

Usage (from the project folder):
  uv run python -I -W ignore scripts/review_lda.py groups [--datasets findlater bogazici] [--conditions ...]
                                                          [--seeds 1 2 3 4 5] [--smoke]
  uv run python -I -W ignore scripts/review_lda.py intervals [--seeds 1 2 3 4 5] [--pause-ms 100] [--smoke]
"""

import argparse
import glob
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from adaptive_lda_ccs import CONDITIONS, RANDOM, LdaScorer, evaluate, standardized_features  # noqa: E402
from anomaly_checks import DURATION, SPEED  # noqa: E402
from anonymize import apply  # noqa: E402
from metric_attack import TRAIN_FRACTION, link, split_users, summarize  # noqa: E402
from privacy_utility import kinematics, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "review"
NAMES = ["raw", "k0", "down1", "down4"]
PAUSE_MS = 50.0
RATE = ["rate_median_ms", "rate_iqr_ms"]
PAUSE = ["pause_count", "pause_mean_ms", "pause_time_frac"]
SMOKE_USERS = {"findlater": 30, "bogazici": 6}
SMOKE_PER_DAY = 60
B_COLUMNS = ["user", "session", "session_date", "segment", "kind"]  # the cached meta's window column is dropped
PIVOT_GAPS = ["1-3 days", ">14 days"]
MIN_PROBE = 10  # Bogazici probe days need >= 10 segments (bogazici_defenses.py)


# ---------------------------------------------------------------- helpers
def out_path(name: str, smoke: bool) -> Path:
    stem, ext = name.rsplit(".", 1)
    return OUT / (f"{stem}_smoke.{ext}" if smoke else name)


def previous(path: Path, smoke: bool) -> list[dict]:
    """Rows of an earlier full run (resume); a smoke run starts fresh."""
    if smoke or not path.exists():
        return []
    return pd.read_csv(path).to_dict("records")


def save(frame: pd.DataFrame, path: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def feature_groups(columns: list[str], dataset: str) -> dict[str, list[str]]:
    """Feature groups of the module docstring, from the actual column list."""
    profile = [c for c in columns if c.startswith("prof_")]
    angle = [c for c in columns if c.startswith("angle_")]
    shape = ["path_eff", "t_peak", "n_submoves", "pause_frac", "turn_mean", *profile, *angle]
    lateral = ["overshoot", "mean_lateral", "max_lateral"]
    if dataset == "findlater":
        endpoint, kind = lateral, []
    else:
        endpoint, kind = ["dir_sin", "dir_cos"], ["is_pc", "is_dd"]
        shape += lateral
    parts = [*DURATION, *SPEED, *endpoint, *shape, *kind]
    if sorted(parts) != sorted(columns):
        raise ValueError(f"{dataset}: groups do not partition the features: {sorted(set(parts) ^ set(columns))}")
    return {"all": list(columns), "duration": list(DURATION), "speed": list(SPEED), "endpoint": endpoint,
            "shape": shape, "no_duration": [c for c in columns if c not in DURATION],
            "dur_speed_endpoint": [*DURATION, *SPEED, *endpoint]}


def definitions(dataset: str, groups: dict[str, list[str]]) -> list[dict]:
    return [{"dataset": dataset, "features": g, "n_features": len(c), "columns": "; ".join(c)} for g, c in groups.items()]


def save_definitions(rows: list[dict], path: Path) -> None:
    """Replace the rows of the datasets just run; keep those of the other dataset (run with --datasets X alone)."""
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["dataset"])
    old = old[~old.dataset.isin({r["dataset"] for r in rows})]
    save(pd.concat([old, pd.DataFrame(rows)], ignore_index=True), path)


def findlater_data(smoke: bool) -> tuple[list, pd.DataFrame]:
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    if smoke:
        users = sorted(meta.user.unique())[: SMOKE_USERS["findlater"]]
        keep = meta.index[meta.user.isin(users)].to_numpy()
        raw = [raw[i] for i in keep]
        meta = meta.loc[keep].reset_index(drop=True)
    return raw, meta


def trajectory_names(raw: list, meta: pd.DataFrame) -> list[str]:
    """Column order of standardized_features (the fixed key order of features.trial_features)."""
    return list(kinematics(raw[:200], meta.iloc[:200]).columns)


# ---------------------------------------------------------------- C3 groups: Findlater
def groups_findlater(conditions: list[str], seeds: list[int], smoke: bool) -> tuple[pd.DataFrame, list[dict]]:
    raw, meta = findlater_data(smoke)
    names = trajectory_names(raw, meta)
    groups = feature_groups(names, "findlater")
    users = meta.user.unique()
    path = out_path("lda_groups_findlater.csv", smoke)
    records = previous(path, smoke)
    done = {(r["condition"], int(r["seed"])) for r in records}
    print(f"findlater: {meta.user.nunique()} users, {len(meta)} movements", flush=True)
    for name in conditions:
        method, strength = CONDITIONS[name]
        if method in RANDOM:
            raise ValueError(f"{name}: random anonymizer; features would have to be redrawn per seed")
        todo = [s for s in seeds if (name, s) not in done]
        if not todo:
            continue
        started = time.time()
        rng = np.random.default_rng(0)  # unused: the four conditions draw no noise
        moves = raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in raw]
        x, ok = standardized_features(moves, meta)
        if x.shape[1] != len(names):
            raise ValueError(f"expected {len(names)} trajectory features, got {x.shape[1]}")
        for seed in todo:
            train_users = split_users(users, TRAIN_FRACTION, seed)
            eval_users = set(users) - train_users
            for group, cols in groups.items():
                xs = x[:, [names.index(c) for c in cols]]
                label = {"dataset": "findlater", "condition": name, "method": method, "strength": strength,
                         "features": group, "n_features": len(cols)}
                records += evaluate(meta, ok, eval_users, {"lda": lambda g, xs=xs: LdaScorer(xs, g)}, seed, label)
            save(pd.DataFrame(records), path)
        frame = pd.DataFrame(records)
        last = frame[(frame.condition == name) & frame.seed.isin(todo)]
        view = last.groupby(["features", "protocol"]).top1.mean().unstack().round(3)
        print(f"== findlater {name} seeds {todo} ({(time.time() - started) / 60:.1f} min)\n{view}", flush=True)
    return pd.DataFrame(records), definitions("findlater", groups)


# ---------------------------------------------------------------- C3 groups: Bogazici
def bogazici_data(smoke: bool) -> tuple[list, pd.DataFrame]:
    from bogazici import raw_segments  # noqa: PLC0415 -- only this subcommand needs the Bogazici modules

    moves, meta = raw_segments()
    meta = meta[B_COLUMNS].reset_index(drop=True)
    if smoke:
        users = sorted(meta.user.unique())[: SMOKE_USERS["bogazici"]]
        keep = np.sort(meta[meta.user.isin(users)].groupby("session").head(SMOKE_PER_DAY).index.to_numpy())
        moves = [moves[i] for i in keep]
        meta = meta.loc[keep].reset_index(drop=True)
    return moves, meta


def groups_bogazici(conditions: list[str], seeds: list[int], smoke: bool) -> tuple[pd.DataFrame, list[dict]]:
    from bogazici import K, REPEATS, bogazici_protocols, lda_scorer  # noqa: PLC0415
    from buffalo import features  # noqa: PLC0415
    from sequences import encode  # noqa: PLC0415

    b_raw, meta = bogazici_data(smoke)
    path = out_path("lda_groups_bogazici.csv", smoke)
    records = previous(path, smoke)
    done = {(r["condition"], int(r["seed"])) for r in records}
    print(f"bogazici: {meta.user.nunique()} users, {meta.session.nunique()} days, {len(meta)} segments", flush=True)
    # column names only (fixed key order of free_features.describe), for the definitions file
    groups = feature_groups(features(b_raw[:200], meta.iloc[:200])[1], "bogazici")
    for name in conditions:
        method, strength = CONDITIONS[name]
        if method in RANDOM:
            raise ValueError(f"{name}: random anonymizer; features would have to be redrawn per seed")
        todo = [s for s in seeds if (name, s) not in done]
        if not todo:
            continue
        started = time.time()
        rng = np.random.default_rng(0)  # unused: the four conditions draw no noise
        moves = b_raw if method == "none" else [apply(method, strength, t, x, y, rng) for t, x, y in b_raw]
        ok = np.array([encode(t, x, y) is not None for t, x, y in moves])  # = to_sequences(moves)[2]
        feats, columns = features(moves, meta)
        groups = feature_groups(columns, "bogazici")
        valid = ok & feats[columns].notna().all(axis=1).to_numpy()
        rows = meta[valid]
        enrol1 = [p for p in bogazici_protocols(rows) if p[0] == "enrol1"]
        gallery = rows[enrol1[0][2]]  # every user's first day: the same gallery for every gap bin
        bins = []
        for protocol, gap, _gallery_mask, probe_mask in enrol1:
            probes = rows[probe_mask].groupby("session").filter(lambda p: len(p) >= MIN_PROBE)
            if not probes.empty:
                bins.append((protocol, gap, probes))
        for group, cols in groups.items():
            users, scores_of = lda_scorer(feats, cols, gallery)  # deterministic fit: once per group
            for seed in todo:
                for protocol, gap, probes in bins:
                    run_rng = np.random.default_rng(seed)  # reset per bin, as in bogazici_defenses.py
                    for repeat in range(REPEATS):
                        result = link(scores_of, users, probes[probes.user.isin(set(users))], K, run_rng)
                        records.append(summarize(result, dataset="bogazici", condition=name, method=method,
                                                 strength=strength, features=group, n_features=len(cols),
                                                 protocol=protocol, group=gap, attacker="lda", repeat=repeat,
                                                 chance=1 / len(users), seed=seed))
        frame = pd.DataFrame(records)
        save(frame, path)
        last = frame[(frame.condition == name) & frame.seed.isin(todo)]
        view = last.groupby(["features", "group"]).top1.mean().unstack().round(3)
        print(f"== bogazici {name} seeds {todo} ({(time.time() - started) / 60:.1f} min)\n{view}", flush=True)
    return pd.DataFrame(records), definitions("bogazici", groups)


# ---------------------------------------------------------------- reference numbers (reproduction check)
def reference_findlater(conditions: list[str]) -> pd.DataFrame | None:
    path = RES / "phase2" / "adaptive_lda_ccs.csv"
    if not path.exists():
        return None
    ref = pd.read_csv(path)
    ref = ref[(ref.attacker == "lda") & ref.condition.isin(conditions)]
    return ref.groupby(["condition", "protocol"]).top1.mean().unstack().round(3)


def reference_bogazici(conditions: list[str]) -> pd.DataFrame | None:
    parts = [pd.read_csv(f).assign(method="none", strength=0.0)
             for f in sorted(glob.glob(str(RES / "phase4" / "bogazici_seed*.csv")))]
    parts += [pd.read_csv(f) for f in sorted(glob.glob(str(RES / "phase7" / "bogazici_defenses*_seed*.csv")))
              if "smoke" not in f]
    if not parts:
        return None
    ref = pd.concat(parts, ignore_index=True)
    ref = ref[(ref.attacker == "lda") & (ref.protocol == "enrol1")].copy()
    name_of = {(m, float(s)): n for n, (m, s) in CONDITIONS.items() if n in conditions}
    ref["condition"] = [name_of.get((m, float(s))) for m, s in zip(ref.method, ref.strength, strict=True)]
    ref = ref.dropna(subset=["condition"])
    return ref.groupby(["condition", "group"]).top1.mean().unstack().round(3)


# ---------------------------------------------------------------- pivots
def pivot(frame: pd.DataFrame, column: str, keep: list[str], rows: list[str], conditions: list[str]) -> pd.DataFrame:
    """Mean Top-1 (over seeds, repeats and task/gap groups) per feature set x condition x protocol side or gap."""
    part = frame[frame[column].isin(keep)]
    table = part.groupby(["features", "condition", column]).top1.mean().unstack(["condition", column])
    order = [(c, k) for c in conditions for k in keep if (c, k) in table.columns]
    return table.reindex(index=[r for r in rows if r in table.index], columns=order).round(3)


def run_groups(args: argparse.Namespace, seeds: list[int]) -> None:
    defs = []
    for dataset in args.datasets:
        if dataset == "findlater":
            frame, d = groups_findlater(args.conditions, seeds, args.smoke)
            frame["side"] = frame.protocol.str.replace("findlater-", "")
            print(f"\nFindlater LDA Top-1 by feature group (chance about {frame.chance.mean():.3f}):")
            print(pivot(frame, "side", ["within", "cross"], [x["features"] for x in d], args.conditions).to_string())
            ref = reference_findlater(args.conditions)
            if ref is not None and not args.smoke:
                print(f"check: 'all' should equal results/phase2/adaptive_lda_ccs.csv (lda):\n{ref.to_string()}")
        else:
            frame, d = groups_bogazici(args.conditions, seeds, args.smoke)
            print(f"\nBogazici LDA Top-1 by feature group, enrol1 (chance {frame.chance.mean():.3f}):")
            print(pivot(frame, "group", PIVOT_GAPS, [x["features"] for x in d], args.conditions).to_string())
            ref = reference_bogazici(args.conditions)
            if ref is not None and not args.smoke:
                print(f"check: 'all' should equal the LDA rows of results/phase4 + phase7 Bogazici runs:\n"
                      f"{ref.reindex(columns=PIVOT_GAPS).to_string()}")
        defs += d
    save_definitions(defs, out_path("lda_groups_definitions.csv", args.smoke))


# ---------------------------------------------------------------- C2a intervals
def interval_stats(t: np.ndarray, pause_ms: float = PAUSE_MS) -> dict[str, float]:
    t = np.asarray(t, dtype=float)
    dt = np.diff(t)
    dt = dt[dt > 0]  # zero intervals ignored (windows() already dropped duplicate timestamps)
    short, long = dt[dt <= pause_ms], dt[dt > pause_ms]
    span = float(t[-1] - t[0])
    q25, q50, q75 = np.percentile(short, [25, 50, 75]) if len(short) else (np.nan, np.nan, np.nan)
    return {"rate_median_ms": float(q50), "rate_iqr_ms": float(q75 - q25), "pause_count": float(len(long)),
            "pause_mean_ms": float(long.mean()) if len(long) else 0.0,
            "pause_time_frac": float(long.sum() / span) if span > 0 else 0.0}


def within_task_z(values: pd.DataFrame, task: pd.Series, ok: np.ndarray) -> np.ndarray:
    """As adaptive_lda_ccs.standardized_features: z-score within task over usable movements, clip at +-6 SD;
    a missing value becomes 0 (the task mean)."""
    values = values.astype(float).copy()
    for _task, part in values[ok].groupby(task[ok]):
        mean, std = part.mean(), part.std().replace(0, 1).fillna(1)
        values.loc[part.index] = ((part - mean) / std).clip(-6, 6)
    return values.fillna(0).to_numpy()


def run_intervals(seeds: list[int], smoke: bool, pause_ms: float = PAUSE_MS) -> None:
    suffix = "" if pause_ms == PAUSE_MS else f"_p{pause_ms:g}"  # the 50 ms run keeps its original file names
    raw, meta = findlater_data(smoke)
    names = trajectory_names(raw, meta)
    stats = pd.DataFrame([interval_stats(t, pause_ms) for t, _x, _y in raw], index=meta.index)[RATE + PAUSE]
    traj, ok = standardized_features(raw, meta)
    timing = pd.DataFrame(within_task_z(stats, meta.task, ok), columns=RATE + PAUSE)
    used = stats[ok]
    print(f"findlater: {meta.user.nunique()} users, {int(ok.sum())} movements; median per-movement rate interval "
          f"{used.rate_median_ms.median():.1f} ms; movements with an interval > {pause_ms:g} ms "
          f"{(used.pause_count > 0).mean():.1%}; median time share in them {used.pause_time_frac.median():.3f}; "
          f"movements without an interval <= {pause_ms:g} ms {used.rate_median_ms.isna().mean():.2%}", flush=True)
    sets = {"rate": RATE, "pause": PAUSE, "rate_pause": RATE + PAUSE}
    matrices = {k: timing[c].to_numpy() for k, c in sets.items()} | {"traj33": traj}
    sets["traj33"] = names
    users = meta.user.unique()
    path = out_path(f"interval_attacker{suffix}.csv", smoke)
    records = previous(path, smoke)
    done = {(r["features"], int(r["seed"])) for r in records}
    for seed in seeds:
        todo = [k for k in matrices if (k, seed) not in done]
        if not todo:
            continue
        started = time.time()
        train_users = split_users(users, TRAIN_FRACTION, seed)
        eval_users = set(users) - train_users
        for key in todo:
            xs = matrices[key]
            label = {"dataset": "findlater", "condition": "raw", "features": key, "n_features": xs.shape[1],
                     "threshold_ms": pause_ms}
            records += evaluate(meta, ok, eval_users, {"lda": lambda g, xs=xs: LdaScorer(xs, g)}, seed, label)
        save(pd.DataFrame(records), path)
        print(f"  seed {seed} done ({time.time() - started:.0f}s)", flush=True)
    frame = pd.DataFrame(records)
    frame["side"] = frame.protocol.str.replace("findlater-", "")
    print(f"\nTiming-only LDA Top-1, Findlater raw (= the events-kept release; chance about {frame.chance.mean():.3f}):")
    print(pivot(frame, "side", ["within", "cross"], list(sets), ["raw"]).to_string())
    ref = reference_findlater(["raw"])
    if ref is not None and not smoke:
        print(f"check: traj33 should equal results/phase2/adaptive_lda_ccs.csv (lda, raw):\n{ref.to_string()}")
    defs = [{"dataset": "findlater", "features": k, "n_features": len(c), "columns": "; ".join(c),
             "threshold_ms": pause_ms} for k, c in sets.items()]
    save(pd.DataFrame(defs), out_path(f"interval_attacker_definitions{suffix}.csv", smoke))


def main() -> None:
    parser = argparse.ArgumentParser(description="Review checks of the LDA attacker (C3 groups, C2a intervals).")
    parser.add_argument("command", choices=["groups", "intervals"])
    parser.add_argument("--datasets", nargs="+", choices=["findlater", "bogazici"], default=["findlater", "bogazici"])
    parser.add_argument("--conditions", nargs="+", choices=NAMES, default=NAMES)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--smoke", action="store_true", help="tiny subset, seed 1, outputs named *_smoke.csv")
    parser.add_argument("--pause-ms", type=float, default=PAUSE_MS,
                        help="intervals: pause threshold in ms (default 50; other values write *_p{T}.csv)")
    args = parser.parse_args()
    seeds = args.seeds or ([1] if args.smoke else [1, 2, 3, 4, 5])
    if args.command == "groups":
        run_groups(args, seeds)
    else:
        run_intervals(seeds, args.smoke, args.pause_ms)


if __name__ == "__main__":
    main()
