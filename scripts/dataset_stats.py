"""Recording volume of the datasets: sessions and hours (for the course report's dataset table).

Duration of a session = last timestamp - first timestamp of its log (it includes idle time).
  findlater  one online session per participant: first trial start to last trial end (cache trials)
  sapimouse  one CSV per session (3-min and 1-min sessions)
  dfl        one CSV per session
  bogazici   one CSV per recording day, users/<u>/training (the part used in the study)
Buffalo raw logs are not on this machine; its figures come from the manuscript (content.js).

Output: results/dataset_stats.csv (one row per dataset) and a printed summary.
Usage: uv run python -I -X utf8 scripts/dataset_stats.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def spans(files: list[Path], column: str, scale: float, user_of) -> pd.DataFrame:
    rows = []
    for file in files:
        try:
            t = pl.read_csv(file, columns=[column], schema_overrides={column: pl.Float64},
                            ignore_errors=True, truncate_ragged_lines=True)[column].drop_nulls()
        except pl.exceptions.PolarsError:
            continue
        if len(t) < 2:
            continue
        rows.append({"user": user_of(file), "session": str(file), "seconds": (t.max() - t.min()) * scale})
    return pd.DataFrame(rows)


def summary(name: str, frame: pd.DataFrame, note: str) -> dict:
    per_user = frame.groupby("user").seconds.sum() / 60
    return {"dataset": name, "users": frame.user.nunique(), "sessions": len(frame),
            "hours_total": round(frame.seconds.sum() / 3600, 1),
            "minutes_per_session_median": round(frame.seconds.median() / 60, 1),
            "minutes_per_user_median": round(per_user.median(), 1), "note": note}


def main() -> None:
    rows = []
    trials = pd.read_parquet(ROOT / "cache" / "findlater" / "trials.parquet")
    session = trials.groupby("user").agg(start=("start_ms", "min"), end=("end_ms", "max"))
    active = trials.assign(d=trials.end_ms - trials.start_ms).groupby("user").d.sum()
    fl = pd.DataFrame({"user": session.index.to_numpy(), "seconds": ((session.end - session.start) / 1000).to_numpy()})
    row = summary("Findlater (desktop)", fl, "one session per participant: 4 tasks x 2 blocks")
    row["active_trial_hours"] = round(active.sum() / 3_600_000, 1)
    rows.append(row)
    sapi = sorted((ROOT / "data" / "sapimouse" / "sapimouse").glob("*/*.csv"))
    sapi_spans = spans(sapi, "client timestamp", 1 / 1000, lambda f: f.parent.name)
    rows.append(summary("SapiMouse", sapi_spans, "all files: 3-min and 1-min sessions"))
    used = set(pd.read_parquet(ROOT / "cache" / "sapimouse" / "segments.parquet", columns=["user"]).user)
    rows.append(summary("SapiMouse (analyzed users)", sapi_spans[sapi_spans.user.isin(used)],
                        "users with usable segments"))
    dfl = sorted((ROOT / "data" / "dfl" / "extracted").glob("*/*.CSV"))
    dfl_spans = spans(dfl, "client timestamp", 1 / 1000, lambda f: f.parent.name)
    rows.append(summary("DFL", dfl_spans, "all files: daily use, Apr-Nov 2018"))
    sessions = set(pd.read_parquet(ROOT / "cache" / "dfl" / "segments.parquet", columns=["session"]).session)
    key = dfl_spans.session.map(lambda s: f"{Path(s).parent.name}/{Path(s).stem}")
    rows.append(summary("DFL (analyzed sessions)", dfl_spans[key.isin(sessions)],
                        "sessions with usable segments; span includes idle time"))
    boun = sorted((ROOT / "data" / "bogazici" / "extracted" / "boun-mouse-dynamics-dataset" / "users")
                  .glob("user*/training/*.csv"))
    rows.append(summary("Bogazici (training part)",
                        spans(boun, "client_timestamp", 1.0, lambda f: f.parent.parent.name),
                        "one CSV per recording day; span includes idle time"))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "dataset_stats.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
