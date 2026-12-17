"""Exercise aggregation only with generated scores in a temporary copy."""

import tempfile, sys, shutil, csv, os, subprocess, pickle
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "code"))
from base import split, tasks
from summarize import test, standard


def read(p):
    with p.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def main():
    test()
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for folder in ["code", "audit", "reference"]:
            shutil.copytree(
                root / folder, d / folder, ignore=shutil.ignore_patterns("__pycache__")
            )
        (d / "private").mkdir()
        ref = read(d / "reference/input_cells.csv")
        for c in standard[:6]:
            for m in ["lda", "ccs", "fcn", "neural"]:
                for s in range(1, 6):
                    test_ids = split(s)[1]
                    allrows = []
                    for r in ref:
                        if r["run"] != c or int(r["seed"]) != s:
                            continue
                        t = tasks.index(r["task"])
                        j = int(r["repeat"])
                        p = int(r["protocol"] == "cross")
                        n = int(r["probes"])
                        g = int(r["gallery"])
                        q = int(r["empty"])
                        u = np.roll(test_ids, 60 * t)[:n]
                        hit = np.arange(n) < int(
                            n
                            * (
                                {
                                    "lda": 0.35,
                                    "ccs": 0.1,
                                    "fcn": 0.05,
                                    "neural": 0.60 if t < 3 else 0.02,
                                }[m]
                            )
                        )
                        for i, val in enumerate(u):
                            ties = g if i < q else (2 if i == q else 1)
                            good = bool(hit[i]) or i < q
                            allrows.append(
                                [s, p, t, j, val, g, i < q, ties, good, ties, good]
                            )
                    target = d / "private" / f"{m}-{c}-{s}.pkl"
                    target.write_bytes(pickle.dumps(np.array(allrows, dtype=np.int32)))

        def calc(script):
            subprocess.run(
                [sys.executable, str(d / "code" / script)],
                cwd=d,
                check=True,
                env={**os.environ, "R25_PLAN": "core"},
            )

        # A missing fit must not yield a four-family maximum.
        last = target.read_bytes()
        target.unlink()
        calc("summarize.py")
        assert len(read(d / "tables/R25.csv")) == 30
        target.write_bytes(last)
        calc("summarize.py")
        calc("verify.py")
        rows = read(d / "tables/R25.csv")
        assert len(rows) == 36 and all(r["winner"] == "neural" for r in rows)
        assert all(42 < float(r["R25"]) < 47 for r in rows)
        assert all(
            float(r["participant_lo95"]) <= float(r["participant_hi95"]) for r in rows
        )
        assert len(read(d / "tables/model_by_split.csv")) == 720
        print("Synthetic aggregation OK. No research results saved.")


if __name__ == "__main__":
    main()
