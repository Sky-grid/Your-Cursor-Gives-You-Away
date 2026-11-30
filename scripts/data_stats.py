"""Dataset statistics for Section IV (data description), one subcommand per open item (windows_tasks_B.md).

Only aggregate numbers are written. Privacy rules (CLAUDE.md rule 6):
  - Buffalo: coordinates, clicks and timestamps only. `buffalo.read_log` reads coordinate and click lines; log lengths read
    only the leading tick of a line (regex ^(\\d{15,})), nothing else.
  - Bogazici: raw CSVs are read with the needed columns only (never `window`); cached meta is cut to user, session,
    session_date right after loading (never `app`).

Subcommands (output: results/data_stats/<name>.csv; a few summary lines on screen):
  segments          users, sessions and segments per dataset and segment cache            -> segment_counts.csv
                    (raw-segment caches = neural input; segments.parquet = hand-crafted features)
  bogazici-span     per user: first/last recording day, gap, calendar span, recording days  -> bogazici_span.csv
  findlater-drops   trials kept for the 60 Hz features per task, and why the others drop     -> findlater_drops.csv
                    (counts the conditions of features.py --resample-hz 60; the feature file is not rebuilt)
  event-rate        per-user median interval of move events (> 0 ms) per dataset             -> event_rate.csv,
                    session median -> user median; bins < 6, 6-12, > 12 ms as in PHASE0         event_rate_users.csv
                    Reads every raw log of the chosen datasets (heavy for dfl, bogazici, buffalo).
  buffalo-logs      length of every Buffalo log (first to last tick), users and sessions     -> buffalo_logs.csv
  findlater-subset  age range and motor impairment of the users we analyse                    -> findlater_subset.csv

Usage: uv run python -I -W ignore scripts/data_stats.py <subcommand> [--datasets ...]
"""

import argparse
import pickle
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache"
OUT = ROOT / "results" / "data_stats"
BINS = (6.0, 12.0)  # ms, as in the PHASE0 event-rate analysis


def save(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / name, index=False)
    print(f"-> results/data_stats/{name}")


def load_meta(path: Path, keep: list[str]) -> pd.DataFrame | None:
    """Meta table of a cached (moves, meta) pickle produced by this repository, cut to `keep` at once."""
    with path.open("rb") as f:
        obj = pickle.load(f)  # noqa: S301 -- produced by this repository's scripts
    if not (isinstance(obj, tuple) and len(obj) == 2 and isinstance(obj[1], pd.DataFrame)):
        return None
    meta = obj[1][[c for c in keep if c in obj[1].columns]].copy()
    del obj
    return meta


# ---------------------------------------------------------------- 1. segments
def counts(meta: pd.DataFrame, dataset: str, source: str) -> dict:
    per = meta.groupby("session").size()
    return {"dataset": dataset, "source_cache": source, "users": meta.user.nunique(), "sessions": len(per),
            "segments": len(meta), "per_session_median": float(per.median()), "per_session_min": int(per.min()),
            "per_session_max": int(per.max())}


def cmd_segments(_args) -> None:
    rows = []
    for dataset in ("sapimouse", "dfl"):
        feats = pd.read_parquet(CACHE / dataset / "segments.parquet", columns=["user", "session"])
        rows.append(counts(feats, dataset, "segments.parquet (features)"))
        for name, label in (("raw_segments_all.pkl", "raw_segments_all.pkl (neural input, prior_attackers.free_raw)"),
                            ("raw_segments.pkl", "raw_segments.pkl (privacy_free.py)")):
            path = CACHE / dataset / name
            if path.exists():
                meta = load_meta(path, ["user", "session"])
                if meta is not None:
                    rows.append(counts(meta, dataset, label))
    for dataset in ("bogazici", "buffalo"):
        meta = load_meta(CACHE / dataset / "raw_segments.pkl", ["user", "session", "session_date"])
        rows.append(counts(meta, dataset, "raw_segments.pkl (neural input)"))
    frame = pd.DataFrame(rows)
    save(frame, "segment_counts.csv")
    print(frame[["dataset", "source_cache", "users", "sessions", "segments"]].to_string(index=False))


# ---------------------------------------------------------------- 2. Bogazici span
def cmd_bogazici_span(_args) -> None:
    import bogazici

    meta = load_meta(CACHE / "bogazici" / "raw_segments.pkl", ["user", "session", "session_date"])
    days = pd.to_datetime(meta.session_date)
    per = meta.assign(day=days).groupby("user").agg(first_day=("day", "min"), last_day=("day", "max"),
                                                    n_days=("day", "nunique"), n_sessions=("session", "nunique"))
    files = pd.Series({u.name: len(list((u / "training").glob("*.csv"))) for u in sorted(bogazici.SRC.glob("user*"))})
    per["training_files"] = files.reindex(per.index)
    per["gap_days"] = (per.last_day - per.first_day).dt.days
    per["span_days"] = per.gap_days + 1  # calendar days covered, first and last day included
    per = per.reset_index()
    per["first_day"], per["last_day"] = per.first_day.dt.date, per.last_day.dt.date
    save(per[["user", "first_day", "last_day", "gap_days", "span_days", "n_days", "n_sessions", "training_files"]],
         "bogazici_span.csv")
    s = per.span_days
    print(f"bogazici: {len(per)} users; span (calendar days, inclusive) median {s.median():g}, min {s.min()}, "
          f"max {s.max()}; recording days median {per.n_days.median():g} (min {per.n_days.min()}, "
          f"max {per.n_days.max()}); training files per user {per.training_files.min()}-{per.training_files.max()}")


# ---------------------------------------------------------------- 3. Findlater drops
def cmd_findlater_drops(_args) -> None:
    from tqdm import tqdm

    from features import CACHE as FC
    from features import KEYS, MIN_SAMPLES, ONSET_PX, resample, trial_features, window_end

    hz = 60.0
    trials = pd.read_parquet(FC / "trials.parquet")
    events = pl.read_parquet(FC / "events.parquet").sort([*KEYS, "t"])
    moves = events.filter(pl.col("event") == "mousemove")
    downs = events.filter(pl.col("event") == "mousedown").group_by(KEYS).agg(pl.col("t").max().alias("last_down"))
    ups = events.filter(pl.col("event") == "mouseup").group_by(KEYS).agg(pl.col("t").max().alias("last_up"))
    grouped = moves.group_by(KEYS, maintain_order=True).agg("t", "x", "y")
    info = trials.set_index(KEYS)
    down_at = {tuple(r[:4]): r[4] for r in downs.iter_rows()}
    up_at = {tuple(r[:4]): r[4] for r in ups.iter_rows()}
    reason: dict[tuple, str] = {}
    for row in tqdm(grouped.iter_rows(), total=grouped.height, desc="trials"):  # same steps as features.main
        key = tuple(row[:4])
        meta = info.loc[key]
        t, x, y = (np.asarray(v, dtype=float) for v in row[4:7])
        begin = meta["start_area_active_ms"] if pd.notna(meta["start_area_active_ms"]) else t[0]
        end = window_end(key[1], down_at.get(key), up_at.get(key), float(meta["end_ms"]))
        keep = (t >= begin) & (t <= end)
        if keep.sum() < MIN_SAMPLES:
            reason[key] = "few_samples"
            continue
        if not meta["amplitude"]:
            reason[key] = "no_amplitude"
            continue
        start = np.array([meta["start_x"], meta["start_y"]], dtype=float)
        goal = np.array([meta["target_x"], meta["target_y"]], dtype=float)
        if np.isnan(start).any() or np.isnan(goal).any():
            start, goal = np.array([x[keep][0], y[keep][0]]), np.array([x[keep][-1], y[keep][-1]])
        tw, xw, yw = resample(t[keep], x[keep], y[keep], hz)
        if len(tw) < MIN_SAMPLES:
            reason[key] = "few_samples"
            continue
        if trial_features(tw, xw, yw, start, goal, float(meta["amplitude"])) is not None:
            reason[key] = "kept"
            continue
        moved = np.hypot(xw - xw[0], yw - yw[0]) > ONSET_PX  # the checks inside trial_features, in order
        if not moved.any():
            reason[key] = "no_movement"
            continue
        onset = int(np.argmax(moved))
        reason[key] = "few_samples" if len(tw) - onset < MIN_SAMPLES or tw[-1] <= tw[onset] else "zero_peak"
    trials["reason"] = [reason.get(k, "no_events") for k in zip(*(trials[c] for c in KEYS), strict=True)]
    table = pd.crosstab(trials.task, trials.reason)
    for col in ("kept", "no_events", "few_samples", "no_amplitude", "no_movement", "zero_peak"):
        if col not in table:
            table[col] = 0
    feats = pd.read_parquet(FC / "features_r60.parquet", columns=["task"]).task.value_counts()
    out = pd.DataFrame({"trials": table.sum(axis=1), "kept": table.kept,
                        "drop_no_events": table.no_events, "drop_few_samples": table.few_samples,
                        "drop_no_amplitude": table.no_amplitude, "drop_no_movement": table.no_movement,
                        "drop_zero_peak": table.zero_peak, "features_r60_rows": feats.reindex(table.index)})
    out.loc["All"] = out.sum()
    out.insert(2, "kept_pct", (100 * out.kept / out.trials).round(2))
    out = out.reset_index(names="task")
    save(out, "findlater_drops.csv")
    print(out.to_string(index=False))
    if (out.kept != out.features_r60_rows).any():
        print("WARNING: recounted kept trials differ from features_r60.parquet")


# ---------------------------------------------------------------- 4. event rate
def summarize_rate(dataset: str, users: pd.Series) -> dict:
    v = users.to_numpy(dtype=float)
    return {"dataset": dataset, "users": len(v), "user_median_min": v.min(), "user_median_p5": np.percentile(v, 5),
            "user_median_median": float(np.median(v)), "user_median_p95": np.percentile(v, 95),
            "user_median_max": v.max(), "frac_lt6": float(np.mean(v < BINS[0])),
            "frac_6_12": float(np.mean((v >= BINS[0]) & (v <= BINS[1]))), "frac_gt12": float(np.mean(v > BINS[1]))}


def positive_median(t: np.ndarray) -> float:
    d = np.diff(np.asarray(t, dtype=float))
    d = d[d > 0]
    return float(np.median(d)) if len(d) else np.nan


def rate_findlater() -> pd.DataFrame:
    from features import KEYS

    ev = pl.read_parquet(CACHE / "findlater" / "events.parquet", columns=[*KEYS, "event", "t"])
    ev = ev.filter(pl.col("event") == "mousemove").sort([*KEYS, "t"])
    ev = ev.with_columns(pl.col("t").diff().over(KEYS).alias("dt")).filter(pl.col("dt") > 0)
    per = ev.group_by("user").agg(pl.col("dt").median().alias("median_ms")).to_pandas()  # one session per user
    return per.assign(sessions=1)


def rate_free(dataset: str) -> pd.DataFrame:
    from free_features import SOURCES, load

    root, pattern, name_re = SOURCES[dataset]
    rows = []
    for path in sorted(root.glob(f"*/{pattern}")):
        if name_re.fullmatch(path.name) is None:
            continue
        try:
            frame = load(path)
        except pl.exceptions.PolarsError:
            continue
        t = frame.filter(pl.col("state").is_in(["Move", "Drag"]))["t"].to_numpy()
        rows.append({"user": path.parent.name, "session": path.stem, "median_ms": positive_median(t)})
    return per_user(pd.DataFrame(rows))


def rate_bogazici() -> pd.DataFrame:
    import bogazici

    rows = []
    for path in sorted(bogazici.SRC.glob("user*/training/*.csv")):
        frame = pl.read_csv(path, columns=["client_timestamp", "state"],
                            schema_overrides={"client_timestamp": pl.Float64}, ignore_errors=True)
        t = frame.filter(pl.col("state").is_in(["Move", "Drag"]))["client_timestamp"].drop_nulls().to_numpy() * 1000
        rows.append({"user": path.parent.parent.name, "session": path.stem, "median_ms": positive_median(t)})
    return per_user(pd.DataFrame(rows))


def rate_buffalo() -> pd.DataFrame:
    import buffalo

    pooled: dict[tuple[str, int], list[np.ndarray]] = {}
    for path in sorted(buffalo.SRC.glob("*.txt")):
        frame = buffalo.read_log(path)
        t = frame.loc[frame.state == "Move", "t"].to_numpy() if len(frame) else np.array([])
        d = np.diff(t)
        pooled.setdefault((path.stem[:3], int(path.stem[3])), []).append(d[d > 0])
    rows = [{"user": u, "session": s, "median_ms": float(np.median(np.concatenate(ds))) if sum(map(len, ds)) else np.nan}
            for (u, s), ds in pooled.items()]
    return per_user(pd.DataFrame(rows))


def per_user(sessions: pd.DataFrame) -> pd.DataFrame:
    sessions = sessions.dropna(subset=["median_ms"])
    return sessions.groupby("user").agg(median_ms=("median_ms", "median"), sessions=("session", "nunique")).reset_index()


def cmd_event_rate(args) -> None:
    readers = {"findlater": rate_findlater, "sapimouse": lambda: rate_free("sapimouse"),
               "dfl": lambda: rate_free("dfl"), "bogazici": rate_bogazici, "buffalo": rate_buffalo}
    summary, users = [], []
    for dataset in args.datasets or list(readers):
        per = readers[dataset]()
        users.append(per.assign(dataset=dataset))
        summary.append(summarize_rate(dataset, per.median_ms))
        s = summary[-1]
        print(f"{dataset}: {s['users']} users; user median {s['user_median_min']:.1f}-{s['user_median_max']:.1f} ms "
              f"(p5-p95 {s['user_median_p5']:.1f}-{s['user_median_p95']:.1f}); <6 {s['frac_lt6']:.2f}, "
              f"6-12 {s['frac_6_12']:.2f}, >12 {s['frac_gt12']:.2f}")
    tag = "" if not args.datasets else "_" + "_".join(args.datasets)
    save(pd.DataFrame(summary).round(3), f"event_rate{tag}.csv")
    save(pd.concat(users)[["dataset", "user", "sessions", "median_ms"]].round(3), f"event_rate_users{tag}.csv")


# ---------------------------------------------------------------- 5. Buffalo logs
TICK = re.compile(rb"^(\d{15,})")


def first_last_tick(path: Path) -> tuple[int | None, int | None]:
    """First and last leading tick of a log; reads the head and tail of the file and parses only the tick."""
    with path.open("rb") as f:
        head = f.read(1 << 16)
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - (1 << 16)))
        tail = f.read()
    first = next((int(m.group(1)) for line in head.splitlines() if (m := TICK.match(line))), None)
    lasts = [int(m.group(1)) for line in tail.splitlines()[1:] if (m := TICK.match(line))]
    if first is None or not lasts:  # rare: scan the whole file, still parsing ticks only
        ticks = []
        with path.open("rb") as f:
            for line in f:
                if m := TICK.match(line):
                    ticks.append(int(m.group(1)))
        return (ticks[0], ticks[-1]) if ticks else (None, None)
    return first, lasts[-1]


def cmd_buffalo_logs(_args) -> None:
    import buffalo

    rows = []
    for path in sorted(buffalo.SRC.glob("*.txt")):
        first, last = first_last_tick(path)
        rows.append({"user": path.stem[:3], "session": int(path.stem[3]) + 1, "keyboard": int(path.stem[4]),
                     "part": path.stem[-1],
                     "date": pd.Timestamp(first // 10 - buffalo.DOTNET_EPOCH_US, unit="us").date() if first else None,
                     "minutes": (last - first) / buffalo.TICKS_PER_MS / 60000 if first is not None else np.nan})
    logs = pd.DataFrame(rows)
    save(logs.round({"minutes": 2}), "buffalo_logs.csv")
    dates = pd.to_datetime(logs.date)
    first_session = dates[logs.session == 1].groupby(logs.user).min()
    gaps = [(dates[logs.session == b].groupby(logs.user).min() - dates[logs.session == a].groupby(logs.user).min()).dt.days
            for a, b in ((1, 2), (2, 3))]
    print(f"  dates {dates.min().date()} to {dates.max().date()}; first sessions {first_session.min().date()} to "
          f"{first_session.max().date()}; median gap s1->s2 {gaps[0].median():g} d, s2->s3 {gaps[1].median():g} d")
    per_session = logs.groupby(["user", "session"]).agg(parts=("part", "nunique"), minutes=("minutes", "sum"))
    sessions_per_user = per_session.groupby("user").size()
    q = logs.minutes.quantile([0.25, 0.5, 0.75])
    qs = per_session.minutes.quantile([0.25, 0.5, 0.75])
    print(f"buffalo: {len(logs)} logs, {logs.user.nunique()} users, {len(per_session)} sessions; "
          f"users with all 3 sessions {(sessions_per_user == 3).sum()}; parts per session "
          f"{per_session.parts.min()}-{per_session.parts.max()}")
    print(f"  log length (min): median {q[0.5]:.1f} (IQR {q[0.25]:.1f}-{q[0.75]:.1f}), "
          f"min {logs.minutes.min():.1f}, max {logs.minutes.max():.1f}")
    print(f"  session total (min): median {qs[0.5]:.1f} (IQR {qs[0.25]:.1f}-{qs[0.75]:.1f})")


# ---------------------------------------------------------------- 6. Findlater subset
def cmd_findlater_subset(_args) -> None:
    q = pd.read_csv(ROOT / "data" / "findlater" / "ParticipantQuestionnaireData N=735.csv",
                    usecols=["ParticipantId", "Age", "SelfReportMotorImpairment", "DeviceType"])
    q["ParticipantId"] = q.ParticipantId.astype(str)
    trials_users = set(pd.read_parquet(CACHE / "findlater" / "trials.parquet", columns=["user"]).user.astype(str))
    feat_users = set(pd.read_parquet(CACHE / "findlater" / "features_r60.parquet", columns=["user"]).user.astype(str))
    desktop = q[q.DeviceType == "DESKTOP"]  # a participant can have a DESKTOP and a TOUCH row (782 rows, file "N=735")
    rows = []
    for label, part in (("all rows of the questionnaire file", q), ("desktop rows (questionnaire)", desktop),
                        ("analysed: desktop rows of users in trials.parquet", desktop[desktop.ParticipantId.isin(trials_users)]),
                        ("analysed: desktop rows of users in features_r60", desktop[desktop.ParticipantId.isin(feat_users)])):
        mi = part.SelfReportMotorImpairment.astype(float)
        rows.append({"group": label, "rows": len(part), "users": part.ParticipantId.nunique(),
                     "age_min": part.Age.min(), "age_max": part.Age.max(),
                     "age_median": part.Age.median(), "mi_yes": int((mi == 1).sum()), "mi_no": int((mi == 0).sum()),
                     "mi_missing": int(mi.isna().sum()),
                     "device_types": ";".join(f"{k}={v}" for k, v in part.DeviceType.value_counts().items())})
    out = pd.DataFrame(rows)
    save(out, "findlater_subset.csv")
    print(out.to_string(index=False))
    print(f"users in trials.parquet: {len(trials_users)}; in features_r60: {len(feat_users)}; "
          f"without a desktop questionnaire row: {len(trials_users - set(desktop.ParticipantId))}")


COMMANDS = {"segments": cmd_segments, "bogazici-span": cmd_bogazici_span, "findlater-drops": cmd_findlater_drops,
            "event-rate": cmd_event_rate, "buffalo-logs": cmd_buffalo_logs, "findlater-subset": cmd_findlater_subset}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--datasets", nargs="*", help="event-rate only: findlater sapimouse dfl bogazici buffalo")
    args = parser.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
