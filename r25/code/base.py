"""Local Round 4 evaluation. No individual data in tables/."""

from pathlib import Path
import os, csv, ast, json, zipfile, re, time, pickle, sys, hashlib
import numpy as np
from collections import defaultdict, Counter

root = Path(__file__).resolve().parents[1]
archive = Path(
    os.environ.get(
        "CURSOR_ZIP",
        Path.home() / "Desktop/Cursor Dataset/mouseandtouchinput-master.zip",
    )
)
private = root / "private"
tables = root / "tables"
audit = root / "audit"
for folder in (private, tables, root / "logs"):
    folder.mkdir(exist_ok=True)
sys.path.insert(0, str(audit))
import anonymize as an
from features import window_end, resample, trial_features

tasks = ["Pointing", "Dragging", "Steering", "Crossing"]
conditions = [
    "uniform",
    "original",
    "count",
    "long_gaps",
    "count_i",
    "long_gaps_i",
    "original_n",
    "raw",
    "down4",
    "k2",
    "down1",
]


def write(name, rows):
    path = tables / name
    with path.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def store(path, obj):
    with path.with_suffix(".tmp").open("wb") as f:
        pickle.dump(obj, f, 5)
    path.with_suffix(".tmp").replace(path)


def load(path):
    with path.open("rb") as f:
        return pickle.load(f)


def extract():
    files = defaultdict(lambda: defaultdict(list))
    rows = []
    with zipfile.ZipFile(archive) as z:
        for fn in z.namelist():
            m = re.search(
                r"UserId=(\d+)_ExperimentId=\d+_DeviceType=DESKTOP_TaskId=(\d+)_TaskName=(\w+)_BlockIndex=(\d+)_Time=\d+\.json$",
                fn,
            )
            if m:
                u, a, t, b = m.groups()
                files[u, t][int(a)].append((u, t, int(b), fn))
        items = sorted(
            it for f in files.values() for it in f[max(f, key=lambda a: (len(f[a]), a))]
        )
        users = sorted({u for u, t in files})
        umap = {u: i for i, u in enumerate(users)}
        for u, task, b, fn in items:
            obj = json.loads(z.read(fn))
            if obj.get("skipped") or obj.get("practice"):
                continue
            for tr in sorted(obj["trials"], key=lambda v: v["index"]):
                e = tr["mouseEvents"]
                end = window_end(
                    task,
                    *[
                        max((j["t"] for j in e if j["e"] == k), default=None)
                        for k in ("mousedown", "mouseup")
                    ],
                    tr["endTime"]
                )
                begin = next(
                    (j["t"] for j in tr["taskEvents"] if j["e"] == "startAreaActive"),
                    -np.inf,
                )
                coords = [
                    (j["t"], j["p"]["X"], j["p"]["Y"])
                    for j in e
                    if j["e"] == "mousemove" and begin <= j["t"] <= end
                ]
                if len(coords) < 5:
                    continue
                t, x, y = np.asarray(coords, float).T
                t, ix = np.unique(t, return_index=True)
                tg = tr["target"]
                start, goal = [
                    np.array([tg[g][a] for a in "XY"], float)
                    for g in ("start", "center")
                ]
                rows.append(
                    (
                        (umap[u], tasks.index(task), b, tr["index"]),
                        (t, x[ix], y[ix]),
                        (start, goal, float(tg["amplitude"])),
                    )
                )
    assert len(rows) == 84752 and len(users) == 414
    meta, moves, targets = zip(*rows)
    # Session group order in the original evaluation is lexical, including the slash after the user code.
    order = np.argsort([u + "/" for u in users])
    store(private / "source.pkl", (np.array(meta), order, moves, targets))
    print("source windows", len(rows), "users", len(users), flush=True)


def transform(m, c):
    t, x, y = m
    if c == "raw":
        return m
    if c in ["down1", "down4"]:
        return an.downsample(*m, int(c[-1]), None)
    if c == "k2":
        return an.canonical_dst(*m, 2, None)
    if c == "uniform":
        return an.canonical(*m, 1.0, None)
    if c.startswith("original"):
        return an.canonical_events(*m, 1.0, None)
    if c.startswith(("count", "long_gaps")):
        return an.canonical_events_pauses(
            *m, 50 if c.startswith("long") else np.inf, None
        )
    raise ValueError(c)


def parts(meta, ok=None):
    groups = defaultdict(list)
    for i, (u, t, b, j) in enumerate(meta):
        if ok is None or ok[i]:
            groups[int(u), int(t), int(b)].append(i)
    return {k: np.array(v, dtype=int) for k, v in groups.items()}


def split(seed):
    ids = np.random.default_rng(seed).permutation(414)
    return sorted(ids[:248].tolist()), sorted(ids[248:].tolist())


def design(groups, order, seed, merged=True, continuous=False):
    rng = np.random.default_rng(seed)
    _, ev = split(seed)
    blank = np.array([], int)
    for proto in ["within", "cross"]:
        for task in range(4):
            if not continuous:
                rng = np.random.default_rng(seed)
            gal = {}
            prob = {}
            for u in ev:
                if proto == "within":
                    g = [groups.get((u, task, 0), blank)]
                    p = [groups.get((u, task, 1), blank)]
                else:
                    g = [
                        groups.get((u, t, b), blank)
                        for t in sorted(range(4), key=tasks.__getitem__)
                        if t != task
                        for b in range(2)
                    ]
                    p = [groups.get((u, task, b), blank) for b in range(2)]
                    if merged:
                        p = [np.concatenate(p)]
                if sum(map(len, g)) < 5:
                    continue
                gal[u] = g
                for j, v in enumerate(p):
                    if len(v) >= 5:
                        prob[u, j] = v
            keys = [(int(u), j) for u in order for j in (0, 1) if (u, j) in prob]
            draws = []
            for r in range(3):
                draw = []
                for key in keys:
                    v = prob[key]
                    if len(v) > 25:
                        v = v[
                            np.random.RandomState(int(rng.integers(1e9))).choice(
                                len(v), 25, replace=False
                            )
                        ]
                    draw.append(v)
                draws.append(draw)
            yield proto, task, gal, keys, draws


def fcn_data(c, moves):
    dif = []
    rates = []
    for m in moves:
        t, x, y = transform(m, c)
        flag = (
            c not in ("count", "long_gaps", "original_n")
            and len(t) > 1
            and np.median(np.diff(t)) > 1000 / 60 + 1
        )
        if flag:
            t, x, y = resample(t, x, y, 60)
        dif.append(np.abs(np.diff(np.stack([x, y], axis=1), axis=0)))
        rates.append(flag)
    return dif, np.array(rates)


if __name__ == "__main__":
    extract()
