"""Convert the Findlater & Zhang (ASSETS 2020) mouse logs into two parquet tables.

Reads only DESKTOP (mouse or other indirect pointing device) block files.

Output (cache/findlater/):
  trials.parquet  one row per trial: user, task, block, trial, timing, outcome, target geometry
  events.parquet  one row per mouse event: user, task, block, trial, event type, t (ms), x, y, button

Usage: uv run python -I scripts/ingest_findlater.py
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "findlater" / "alldata"
OUT = ROOT / "cache" / "findlater"
NAME = re.compile(
    r"UserId=(?P<user>\d+)_ExperimentId=(?P<exp>\d+)_DeviceType=(?P<device>\w+)_TaskId=(?P<task_id>\d+)"
    r"_TaskName=(?P<task>\w+)_BlockIndex=(?P<block>\d+)_Time=\d+\.json"
)


def select_attempts(files: list[Path]) -> list[Path]:
    """Keep one attempt per (user, device, task).

    Two participants restarted a task (new TaskId) after one block. Keep the attempt with the
    most blocks; on a tie keep the later TaskId.
    """
    attempts: dict[tuple[str, str, str], dict[int, list[Path]]] = {}
    for path in files:
        match = NAME.fullmatch(path.name)
        if match is None:
            sys.exit(f"unexpected file name: {path.name}")
        attempts.setdefault((match["user"], match["device"], match["task"]), {}).setdefault(
            int(match["task_id"]), []).append(path)
    kept: list[Path] = []
    for by_id in attempts.values():
        best = max(by_id, key=lambda task_id: (len(by_id[task_id]), task_id))
        kept.extend(by_id[best])
    return sorted(kept)


def main() -> None:
    files = select_attempts(sorted(SOURCE.glob("userid*/*.json")))
    trials: list[dict] = []
    events: list[tuple] = []
    skipped = 0
    for path in tqdm(files, desc="files"):
        match = NAME.fullmatch(path.name)
        if match is None:
            sys.exit(f"unexpected file name: {path.name}")
        if match["device"] != "DESKTOP":
            continue
        block = json.loads(path.read_text(encoding="utf-8"))
        if block.get("skipped") or block.get("practice"):
            skipped += 1
            continue
        user, task, block_index = int(match["user"]), match["task"], int(match["block"])
        for trial in block["trials"]:
            target = trial.get("target") or {}
            center, start = target.get("center") or {}, target.get("start") or {}
            task_events = trial.get("taskEvents") or []
            active = next((e["t"] for e in task_events if e.get("e") == "startAreaActive"), None)
            trials.append({
                "user": user, "experiment": int(match["exp"]), "task": task,
                "block": block_index, "trial": trial["index"],
                "start_ms": trial["startTime"], "end_ms": trial["endTime"],
                "start_area_active_ms": active,
                "success": trial.get("success"), "errors": trial.get("errors"),
                "is_outlier": trial.get("isOutlier"), "restarts": len(trial.get("restarts") or []),
                "target_x": center.get("X"), "target_y": center.get("Y"),
                "width": target.get("width"), "amplitude": target.get("amplitude"),
                "start_x": start.get("X"), "start_y": start.get("Y"),
                "screen_w": block.get("screenWidth"), "screen_h": block.get("screenHeight"),
                "n_mouse_events": len(trial["mouseEvents"]),
            })
            for event in trial["mouseEvents"]:
                point = event.get("p") or {}
                events.append((user, task, block_index, trial["index"], event["e"], event["t"],
                               point.get("X"), point.get("Y"), event.get("btn")))
    OUT.mkdir(parents=True, exist_ok=True)
    trial_frame = pd.DataFrame(trials)
    event_frame = pd.DataFrame(events, columns=["user", "task", "block", "trial", "event", "t",
                                                "x", "y", "button"])
    trial_frame.to_parquet(OUT / "trials.parquet", index=False)
    event_frame.to_parquet(OUT / "events.parquet", index=False)
    print(f"users={trial_frame.user.nunique()} trials={len(trial_frame)} "
          f"events={len(event_frame)} skipped_blocks={skipped}")


if __name__ == "__main__":
    main()
