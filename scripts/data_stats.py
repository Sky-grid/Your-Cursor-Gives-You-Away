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
  cursor-time       how much cursor time each dataset holds, per session and user (2026-12-02) -> cursor_time.csv,
                    span, active time (move intervals <= 300 / 1,000 ms), segment time before    cursor_time_sessions.csv
                    and after the 400 cap, where active time is lost, one probe of 25 segments   (per session; holds
                    (Findlater: trials). Reads every raw log of the chosen datasets; Buffalo first. Buffalo rows: not
                    for public release)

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


# ---------------------------------------------------------------- 7. cursor time
# How much cursor data the datasets really hold (2026-12-02). Per session:
#   span      first to last event (Buffalo: coordinate and click lines only, summed over the two log parts)
#   active    sum of the intervals 0 < dt <= 300 ms (free_features.PAUSE_MS) between neighbouring move events
#             (Move/Drag); 1,000 ms as a sensitivity threshold
#   seg_all   duration of every segment passing free_features.segments, before the 400-per-session cap
#   seg_used  duration of the segments in the attackers' raw-segment cache (as in segment_counts.csv:
#             raw_segments.pkl for Buffalo and Bogazici, raw_segments_all.pkl for SapiMouse and DFL)
#   breaks / drop_* / not_used   where active time is lost between `active` and `seg_used`
#   query     one probe = QUERY_K consecutive cached segments of a session (buffalo.probe_chunks): segment time
#             and wall-clock time from the first segment's start to the last one's end
# Findlater (one session per user): span and active from events.parquet; trials_mt = movement time (mt_ms) of the
# trials kept in features_r60.parquet; query = QUERY_K consecutive kept trials of one task block.
QUERY_K = 25  # buffalo.K
CAP = 400  # segments per session (Bogazici: per day) in the raw-segment caches
ACTIVE_MS = (300.0, 1000.0)
MOVING = ["Move", "Drag"]
RUN_OUTCOMES = ("kept", "few_samples", "short", "long", "near")
CT_ORDER = ("buffalo", "findlater", "sapimouse", "dfl", "bogazici")
MINUTE_MEASURES = {
    "span_min": "T_span: first to last event",
    "active300_min": "T_active: move-event intervals 0 < dt <= 300 ms",
    "active1000_min": "T_active, 1,000 ms threshold (sensitivity)",
    "seg_all_min": "T_seg_all: segments passing the free_features rule, before the 400 cap",
    "seg_used_min": "T_seg_used: segments in the attackers' raw-segment cache",
    "trials_mt_min": "Findlater: movement time (mt_ms) of the kept trials",
    "breaks_min": "active time outside every run (run cut by a button or scroll event or a Move/Drag switch)",
    "drop_few_samples_min": "runs with fewer than 5 events",
    "drop_short_min": "runs shorter than 100 ms",
    "drop_long_min": "runs longer than 4,000 ms",
    "drop_near_min": "runs with a straight-line distance under 40 px",
    "not_used_min": "T_seg_all - T_seg_used: 400 cap (Buffalo, Bogazici: also < 5 distinct timestamps)",
}
COUNT_MEASURES = {
    "segments_all": "segments passing the free_features rule (before the cap)",
    "segments_used": "segments in the raw-segment cache",
    "n_trials": "Findlater: kept trials (features_r60)",
    "clicks": "Buffalo: click lines (Left/Right), each counted once as in buffalo.read_log",
}
QUERY_MEASURES = {
    "query_seg_s": "one probe: summed duration of its 25 segments (Findlater: mt of 25 trials)",
    "query_wall_s": "one probe: wall clock from the first segment's start to the last one's end",
}


def active_ms(t: np.ndarray, limit: float) -> float:
    d = np.diff(np.asarray(t, dtype=float))
    return float(d[(d > 0) & (d <= limit)].sum())


def run_times(frame: pl.DataFrame) -> dict[str, float]:
    """The loop of free_features.segments with every run of move events classified (time in ms per outcome).

    The kept runs are the segments of free_features.segments; cmd_cursor_time checks their number against the caches."""
    from free_features import MAX_MS, MIN_MS, MIN_PX, MIN_SAMPLES, PAUSE_MS

    t = frame["t"].to_numpy()
    x = frame["x"].to_numpy()
    y = frame["y"].to_numpy()
    state = frame["state"].to_numpy()
    moving = np.isin(state, MOVING)
    out: dict[str, float] = dict.fromkeys(RUN_OUTCOMES, 0.0) | {"n_kept": 0}
    begin = None
    for i in range(len(t) + 1):
        breaks = (i == len(t) or not moving[i] or
                  (begin is not None and (t[i] - t[i - 1] > PAUSE_MS or state[i] != state[begin])))
        if begin is not None and breaks:
            last = i - 1
            duration = float(t[last] - t[begin])
            if i - begin < MIN_SAMPLES:
                outcome = "few_samples"
            elif duration < MIN_MS:
                outcome = "short"
            elif duration > MAX_MS:
                outcome = "long"
            elif float(np.hypot(x[last] - x[begin], y[last] - y[begin])) < MIN_PX:
                outcome = "near"
            else:
                outcome = "kept"
                out["n_kept"] += 1
            out[outcome] += duration
            begin = None
        if i < len(t) and moving[i] and begin is None:
            begin = i
    return out


def cursor_sources(dataset: str):
    """One dict per session: user, session (as in the caches), frames (t ms, x, y, state; Buffalo: one per log part),
    Buffalo also: part offsets (ms from the session's first logged event), clicks, parts in time order."""
    if dataset in ("sapimouse", "dfl"):
        from free_features import SOURCES, load

        root, pattern, name_re = SOURCES[dataset]
        for path in sorted(root.glob(f"*/{pattern}")):
            if name_re.fullmatch(path.name) is None:
                continue
            try:
                frame = load(path)
            except pl.exceptions.PolarsError:
                continue
            yield {"user": path.parent.name, "session": f"{path.parent.name}/{path.stem}", "frames": [frame]}
    elif dataset == "bogazici":
        import bogazici

        for path in sorted(bogazici.SRC.glob("user*/training/*.csv")):  # needed columns only, never `window`
            frame = pl.read_csv(path, columns=["client_timestamp", "x", "y", "state"],
                                schema_overrides={"client_timestamp": pl.Float64, "x": pl.Float64, "y": pl.Float64},
                                ignore_errors=True)
            frame = frame.drop_nulls(["client_timestamp", "x", "y"]).filter(  # as bogazici.raw_segments
                (pl.col("x") >= 0) & (pl.col("y") >= 0) & (pl.col("x") < 10000) & (pl.col("y") < 10000))
            frame = frame.with_columns((pl.col("client_timestamp") * 1000).alias("t")).select(["t", "x", "y", "state"])
            user = path.parent.parent.name
            yield {"user": user, "session": f"{user}/{path.stem}", "frames": [frame]}
    elif dataset == "buffalo":
        import buffalo

        groups: dict[tuple[str, int], list[Path]] = {}
        for path in sorted(buffalo.SRC.glob("*.txt")):
            groups.setdefault((path.stem[:3], int(path.stem[3])), []).append(path)
        for (user, session), parts in sorted(groups.items()):
            frames, firsts, clicks = [], {}, 0
            for part in sorted(parts):  # the order of buffalo.raw_segments
                log = buffalo.read_log(part)  # coordinate and click lines only
                if log.empty:
                    continue
                firsts[part.stem[-1]] = int(log.tick.iloc[0])
                clicks += int((log.state == "Pressed").sum())
                frames.append(pl.from_pandas(log[["t", "x", "y", "state"]]))
                del log
            start = min(firsts.values()) if firsts else 0
            ticks = list(firsts.values())
            yield {"user": f"B{user}", "session": f"B{user}/s{session + 1}", "frames": frames, "clicks": clicks,
                   "offsets": {p: (v - start) / buffalo.TICKS_PER_MS for p, v in firsts.items()},
                   "parts_in_order": ticks == sorted(ticks)}


def session_times(dataset: str) -> tuple[pd.DataFrame, dict, int]:
    """Raw pass: per-session times in ms; Buffalo part offsets; Buffalo sessions whose parts are in time order."""
    from tqdm import tqdm

    rows, offsets, in_order = [], {}, 0
    for src in tqdm(cursor_sources(dataset), desc=f"{dataset} sessions", leave=False):
        row = {"dataset": dataset, "user": src["user"], "session": src["session"], "span": 0.0, "active300": 0.0,
               "active1000": 0.0} | dict.fromkeys(RUN_OUTCOMES, 0.0) | {"segments_all": 0}
        for frame in src["frames"]:
            if frame.height == 0:
                continue
            t = frame["t"].to_numpy()
            row["span"] += float(t.max() - t.min())
            moves = frame.filter(pl.col("state").is_in(MOVING))["t"].to_numpy()
            row["active300"] += active_ms(moves, ACTIVE_MS[0])
            row["active1000"] += active_ms(moves, ACTIVE_MS[1])
            runs = run_times(frame)
            for key in RUN_OUTCOMES:
                row[key] += runs[key]
            row["segments_all"] += runs["n_kept"]
        if dataset == "buffalo":
            row["clicks"] = src["clicks"]
            offsets[src["session"]] = src["offsets"]
            in_order += src["parts_in_order"]
        rows.append(row)
        del src
    return pd.DataFrame(rows), offsets, in_order


def cached_segments(dataset: str) -> pd.DataFrame:
    """Start and end (ms) of every cached raw segment with user, session (Buffalo: part); nothing else is kept."""
    name = "raw_segments.pkl" if dataset in ("buffalo", "bogazici") else "raw_segments_all.pkl"
    with (CACHE / dataset / name).open("rb") as f:
        moves, meta = pickle.load(f)  # noqa: S301 -- produced by this repository's scripts
    keep = ["user", "session"] + (["part"] if dataset == "buffalo" else [])
    frame = meta[keep].reset_index(drop=True).copy()
    del meta  # Bogazici's meta also holds `app`: dropped here, never read
    frame["user"] = frame["user"].astype(str)
    frame["start_ms"] = np.array([float(m[0][0]) for m in moves])
    frame["end_ms"] = np.array([float(m[0][-1]) for m in moves])
    del moves
    return frame


def query_chunks(seg: pd.DataFrame, offsets: dict | None = None) -> pd.DataFrame:
    """Consecutive chunks of QUERY_K segments within each session, in cache order (buffalo.probe_chunks)."""
    seg = seg.assign(dur_ms=seg.end_ms - seg.start_ms)
    if offsets is not None:  # Buffalo: times restart in each log part; put both parts on the session clock
        shift = np.array([offsets[s][p] for s, p in zip(seg.session, seg.part, strict=True)])
        seg = seg.assign(start_ms=seg.start_ms + shift, end_ms=seg.end_ms + shift)
    seg = seg.assign(chunk=seg.groupby("session", sort=False).cumcount() // QUERY_K)
    q = seg.groupby(["session", "chunk"], sort=False).agg(user=("user", "first"), n=("user", "size"),
                                                         seg_ms=("dur_ms", "sum"), first=("start_ms", "min"),
                                                         last=("end_ms", "max")).reset_index()
    q = q[q.n == QUERY_K]
    return pd.DataFrame({"user": q.user, "session": q.session, "query_seg_s": q.seg_ms / 1000,
                         "query_wall_s": (q["last"] - q["first"]) / 1000})


def free_cursor_time(dataset: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw, offsets, in_order = session_times(dataset)
    seg = cached_segments(dataset)
    used = seg.assign(dur_ms=seg.end_ms - seg.start_ms).groupby("session").agg(
        seg_used=("dur_ms", "sum"), segments_used=("dur_ms", "size"))
    queries = query_chunks(seg, offsets if dataset == "buffalo" else None)
    per_q = queries.groupby("session").agg(n_queries=("query_seg_s", "size"), query_seg_median_s=("query_seg_s", "median"),
                                           query_wall_median_s=("query_wall_s", "median"))
    s = raw.merge(used, left_on="session", right_index=True, how="left").merge(
        per_q, left_on="session", right_index=True, how="left")
    s[["seg_used", "segments_used", "n_queries"]] = s[["seg_used", "segments_used", "n_queries"]].fillna(0)
    s["seg_all"] = s["kept"]
    s["breaks"] = s.active300 - s[list(RUN_OUTCOMES)].sum(axis=1)
    s["not_used"] = s.seg_all - s.seg_used
    s["capped"] = s.segments_all > CAP
    for key in ("span", "active300", "active1000", "seg_all", "seg_used", "breaks", "not_used"):
        s[f"{key}_min"] = s[key] / 60000
    for key in ("few_samples", "short", "long", "near"):
        s[f"drop_{key}_min"] = s[key] / 60000
    expected = np.minimum(s.segments_all, CAP)
    exact = int((s.segments_used == expected).sum())
    below = int((s.segments_used <= expected).sum())
    notes = {"seg_used_min": f"cache count = min(segments_all, {CAP}) in {exact}/{len(s)} sessions"
                             + ("" if dataset in ("sapimouse", "dfl") else f", <= in {below}/{len(s)}")
                             + f"; cache sessions not in the raw pass: {len(set(seg.session) - set(s.session))}"}
    if dataset == "buffalo":
        logs = pd.read_csv(OUT / "buffalo_logs.csv")  # session totals of buffalo-logs (all lines, first to last tick)
        total = logs.groupby(["user", "session"]).minutes.sum()
        total.index = [f"B{u:03d}/s{v}" if isinstance(u, int | np.integer) else f"B{u}/s{v}" for u, v in total.index]
        diff = (s.set_index("session").span_min - total.reindex(s.session).to_numpy()).abs()
        notes["span_min"] = (f"vs buffalo_logs.csv session totals: |diff| median {diff.median():.2f} min, "
                             f"max {diff.max():.2f} min ({diff.notna().sum()} sessions)")
        notes["query_wall_s"] = f"log parts in time order in {in_order}/{len(s)} sessions"
    keep = ["dataset", "user", "session", "span_min", "active300_min", "active1000_min", "seg_all_min", "segments_all",
            "seg_used_min", "segments_used", "capped", "breaks_min", "drop_few_samples_min", "drop_short_min",
            "drop_long_min", "drop_near_min", "not_used_min", "n_queries", "query_seg_median_s", "query_wall_median_s"]
    return s[keep + (["clicks"] if dataset == "buffalo" else [])], queries, notes


def findlater_cursor_time() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    from features import KEYS

    ev = pl.read_parquet(CACHE / "findlater" / "events.parquet", columns=[*KEYS, "event", "t"])
    span = ev.group_by("user").agg((pl.col("t").max() - pl.col("t").min()).cast(pl.Float64).alias("span"))
    moves = ev.filter(pl.col("event") == "mousemove").sort(["user", "t"]).with_columns(
        pl.col("t").diff().over("user").cast(pl.Float64).alias("dt"))
    active = moves.group_by("user").agg(
        *[pl.col("dt").filter((pl.col("dt") > 0) & (pl.col("dt") <= lim)).sum().alias(f"active{lim:.0f}")
          for lim in ACTIVE_MS])
    s = span.join(active, on="user", how="left").to_pandas()
    feats = pd.read_parquet(CACHE / "findlater" / "features_r60.parquet", columns=[*KEYS, "mt_ms"])
    trials = pd.read_parquet(CACHE / "findlater" / "trials.parquet", columns=[*KEYS, "start_ms", "end_ms"])
    mt = feats.groupby("user").agg(trials_mt=("mt_ms", "sum"), n_trials=("mt_ms", "size"))
    f = feats.merge(trials, on=KEYS, how="left").sort_values(KEYS)
    f["chunk"] = f.groupby(["user", "task", "block"]).cumcount() // QUERY_K
    q = f.groupby(["user", "task", "block", "chunk"]).agg(n=("mt_ms", "size"), seg=("mt_ms", "sum"),
                                                          first=("start_ms", "min"), last=("end_ms", "max")).reset_index()
    blocks = q.groupby(["user", "task", "block"]).n.max()
    q = q[q.n == QUERY_K]
    queries = pd.DataFrame({"user": q.user.astype(str), "session": q.user.astype(str), "query_seg_s": q.seg / 1000,
                            "query_wall_s": (q["last"] - q["first"]) / 1000})
    per_q = queries.groupby("session").agg(n_queries=("query_seg_s", "size"), query_seg_median_s=("query_seg_s", "median"),
                                           query_wall_median_s=("query_wall_s", "median"))
    s = s.merge(mt, left_on="user", right_index=True, how="left")
    s["user"] = s.user.astype(str)
    s = s.assign(dataset="findlater", session=s.user).merge(per_q, left_on="session", right_index=True, how="left")
    s["n_queries"] = s.n_queries.fillna(0)
    for key in ("span", "active300", "active1000", "trials_mt"):
        s[f"{key}_min"] = s[key] / 60000
    notes = {"query_seg_s": f"{len(q)} probes from {len(blocks)} task blocks; blocks with < {QUERY_K} kept trials "
                            f"give none ({int((blocks < QUERY_K).sum())} blocks)",
             "query_wall_s": "first trial start to last trial end (trials.parquet), breaks between trials included",
             "span_min": "events.parquet: desktop blocks without practice or skipped blocks; one session per user"}
    keep = ["dataset", "user", "session", "span_min", "active300_min", "active1000_min", "trials_mt_min", "n_trials",
            "n_queries", "query_seg_median_s", "query_wall_median_s"]
    return s[keep], queries, notes


def spread(prefix: str, v: pd.Series) -> dict:
    v = pd.to_numeric(v, errors="coerce").dropna().to_numpy(dtype=float)
    if not len(v):
        return {}
    return {f"{prefix}_median": float(np.median(v)), f"{prefix}_q1": float(np.percentile(v, 25)),
            f"{prefix}_q3": float(np.percentile(v, 75)), f"{prefix}_min": float(v.min()), f"{prefix}_max": float(v.max())}


def cursor_rows(dataset: str, sessions: pd.DataFrame, queries: pd.DataFrame, notes: dict) -> list[dict]:
    rows = []
    for col, text in (MINUTE_MEASURES | COUNT_MEASURES).items():
        if col not in sessions:
            continue
        minutes = col.endswith("_min")
        v, per_user = sessions[col].astype(float), sessions.groupby("user")[col].sum().astype(float)
        row = {"dataset": dataset, "measure": col, "definition": text, "unit": "min" if minutes else "count",
               "sessions": int(v.notna().sum()), "users": len(per_user)} | spread("s", v) | spread("u", per_user)
        row |= {"total": v.sum() / 60 if minutes else v.sum(), "total_unit": "h" if minutes else "count"}
        if col == "seg_used_min":
            row["sessions_capped"] = int(sessions.capped.sum())
        rows.append(row | {"note": notes.get(col, "")})
    for col, text in QUERY_MEASURES.items():
        rows.append({"dataset": dataset, "measure": col, "definition": text, "unit": "s",
                     "sessions": queries.session.nunique(), "users": queries.user.nunique(), "queries": len(queries)}
                    | spread("q", queries[col]) | {"note": notes.get(col, "")})
    return rows


def cmd_cursor_time(args) -> None:
    chosen = args.datasets or list(CT_ORDER)
    unknown = sorted(set(chosen) - set(CT_ORDER))
    if unknown:
        sys.exit(f"unknown datasets {unknown}; choose from {list(CT_ORDER)}")
    chosen = [d for d in CT_ORDER if d in chosen]  # Buffalo first
    tag = "" if set(chosen) == set(CT_ORDER) else "_" + "_".join(chosen)
    names = (f"cursor_time{tag}.csv", f"cursor_time_sessions{tag}.csv")
    existing = [n for n in names if (OUT / n).exists()]
    if existing:
        sys.exit(f"{', '.join(existing)} exists in results/data_stats; not overwriting. Move it first.")
    summary, sessions = [], []
    for dataset in chosen:
        s, q, notes = findlater_cursor_time() if dataset == "findlater" else free_cursor_time(dataset)
        sessions.append(s)
        summary += cursor_rows(dataset, s, q, notes)
    columns = ["dataset", "measure", "definition", "unit", "sessions", "users", "sessions_capped",
               "s_median", "s_q1", "s_q3", "s_min", "s_max", "u_median", "u_q1", "u_q3", "u_min", "u_max",
               "total", "total_unit", "queries", "q_median", "q_q1", "q_q3", "q_min", "q_max", "note"]
    table = pd.DataFrame(summary).reindex(columns=columns)
    save(table.round(3), names[0])
    save(pd.concat(sessions, ignore_index=True).round(3), names[1])
    view = table[["dataset", "measure", "unit", "sessions", "s_median", "s_q1", "s_q3", "u_median", "total",
                  "total_unit", "queries", "q_median", "q_q1", "q_q3"]]
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(view.round(2).to_string(index=False))
        notes = table.loc[table.note.fillna("") != "", ["dataset", "measure", "note"]]
        print(notes.to_string(index=False))


COMMANDS = {"segments": cmd_segments, "bogazici-span": cmd_bogazici_span, "findlater-drops": cmd_findlater_drops,
            "event-rate": cmd_event_rate, "buffalo-logs": cmd_buffalo_logs, "findlater-subset": cmd_findlater_subset,
            "cursor-time": cmd_cursor_time}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=list(COMMANDS))
    parser.add_argument("--datasets", nargs="*",
                        help="event-rate and cursor-time only: buffalo findlater sapimouse dfl bogazici")
    args = parser.parse_args()
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
