"""Cross-session linkage on free-form mouse data (SapiMouse, DFL), motor features at 60 Hz.

Same attacker as linkage_baseline.py: shrinkage LDA on z-scored segment features, probe
sessions linked by summing log-probabilities over k random segments.

sapimouse  enrol on the 3-minute session, probe the 1-minute session. Users whose two sessions
           fall on different dates are reported separately.
dfl        enrol on each user's first recording day; probe every later session, grouped by the
           gap in days to the enrolment day. Other sessions from the enrolment day are the
           "same day" reference.

Usage: uv run python -I scripts/linkage_free.py sapimouse|dfl
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase0"
SEED = 20261009
PROBE_SEGMENTS = [1, 5, 10, 25, 50]
REPEATS = 5
MIN_GALLERY = 30
MIN_PROBE = 10
NON_FEATURES = {"user", "session", "session_date", "session_kind", "segment", "kind"}
GAP_BINS = [(-1, 0, "same day"), (1, 3, "1-3 days"), (4, 14, "4-14 days"), (15, 10**4, ">14 days")]


def prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    columns = [c for c in frame.columns if c not in NON_FEATURES]
    data = frame.astype(dict.fromkeys(columns, float))
    values = data[columns].fillna(data[columns].median())
    std = values.std().replace(0, 1)
    data[columns] = ((values - values.mean()) / std).clip(-6, 6)
    return data, columns


def ranks(model: LinearDiscriminantAnalysis, probe: pd.DataFrame, columns: list[str], k: int,
          rng: np.random.Generator) -> pd.DataFrame:
    classes = np.array(model.classes_)
    out = []
    for session, part in probe.groupby("session"):
        rows = part if len(part) <= k else part.sample(k, random_state=int(rng.integers(1e9)))
        score = model.predict_log_proba(rows[columns].to_numpy()).sum(axis=0)
        user = part.user.iloc[0]
        rank = int(np.where(classes[np.argsort(-score)] == user)[0][0]) + 1
        out.append({"session": session, "user": user, "rank": rank})
    return pd.DataFrame(out)


def fit(gallery: pd.DataFrame, columns: list[str]) -> LinearDiscriminantAnalysis:
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    return model.fit(gallery[columns].to_numpy(), gallery.user.to_numpy())


def sapimouse(data: pd.DataFrame, columns: list[str], rng: np.random.Generator) -> pd.DataFrame:
    dates = data.groupby(["user", "session_kind"]).session_date.first().unstack()
    cross_date = set(dates.index[dates["1min"] != dates["3min"]])
    gallery = data[data.session_kind == "3min"]
    counts = gallery.user.value_counts()
    enrolled = set(counts[counts >= MIN_GALLERY].index)
    gallery = gallery[gallery.user.isin(enrolled)]
    probe = data[(data.session_kind == "1min") & data.user.isin(enrolled)]
    probe = probe.groupby("session").filter(lambda p: len(p) >= MIN_PROBE)
    model = fit(gallery, columns)
    records = []
    for k in PROBE_SEGMENTS:
        for repeat in range(REPEATS):
            result = ranks(model, probe, columns, k, rng)
            for group, part in [("all", result), ("different date", result[result.user.isin(cross_date)]),
                                ("same date", result[~result.user.isin(cross_date)])]:
                records.append({"group": group, "k": k, "repeat": repeat, "users": len(enrolled),
                                "probes": len(part), "top1": (part["rank"] == 1).mean(),
                                "top5": (part["rank"] <= 5).mean(), "chance": 1 / len(enrolled)})
    return pd.DataFrame(records)


def dfl(data: pd.DataFrame, columns: list[str], rng: np.random.Generator) -> pd.DataFrame:
    first_day = data.groupby("user").session_date.min()
    data = data.assign(gap=(pd.to_datetime(data.session_date) -
                            pd.to_datetime(data.user.map(first_day))).dt.days)
    # Enrolment: the first recording day, minus one held-out session for the same-day reference
    # when that day has more than one session.
    day0 = data[data.gap == 0]
    held = {}
    for user, part in day0.groupby("user"):
        sessions = sorted(part.session.unique())
        if len(sessions) > 1:
            held[user] = sessions[-1]
    gallery = day0[~day0.session.isin(set(held.values()))]
    counts = gallery.user.value_counts()
    enrolled = set(counts[counts >= MIN_GALLERY].index)
    gallery = gallery[gallery.user.isin(enrolled)]
    probe = data[data.user.isin(enrolled) & ((data.gap > 0) | data.session.isin(set(held.values())))]
    probe = probe.groupby("session").filter(lambda p: len(p) >= MIN_PROBE)
    gap_of = probe.groupby("session").gap.first()
    model = fit(gallery, columns)
    records = []
    for k in PROBE_SEGMENTS:
        for repeat in range(REPEATS):
            result = ranks(model, probe, columns, k, rng)
            result["gap"] = result.session.map(gap_of)
            for low, high, label in GAP_BINS:
                part = result[(result.gap >= low) & (result.gap <= high)]
                if part.empty:
                    continue
                records.append({"group": label, "k": k, "repeat": repeat, "users": len(enrolled),
                                "probe_users": part.user.nunique(), "probes": len(part),
                                "top1": (part["rank"] == 1).mean(), "top5": (part["rank"] <= 5).mean(),
                                # Per-user (macro) averages: heavy users dominate the session counts.
                                "top1_macro": part.groupby("user")["rank"].apply(
                                    lambda r: (r == 1).mean()).mean(),
                                "top5_macro": part.groupby("user")["rank"].apply(
                                    lambda r: (r <= 5).mean()).mean(),
                                "chance": 1 / len(enrolled)})
    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["sapimouse", "dfl"])
    args = parser.parse_args()
    frame = pd.read_parquet(ROOT / "cache" / args.dataset / "segments.parquet")
    data, columns = prepare(frame)
    rng = np.random.default_rng(SEED)
    result = sapimouse(data, columns, rng) if args.dataset == "sapimouse" else dfl(data, columns, rng)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / f"linkage_{args.dataset}.csv", index=False)
    cols = [c for c in ["top1", "top5", "top1_macro", "top5_macro", "chance", "probes", "probe_users"] if c in result]
    summary = result.groupby(["group", "k"])[cols].mean().round(3)
    print(summary.to_string())


if __name__ == "__main__":
    main()
