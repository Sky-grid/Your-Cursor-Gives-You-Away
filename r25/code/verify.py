from summarize import *


def checks():
    test()
    hist = read(root / "reference" / "archive_21.csv")
    assert len(hist) == 42 and max(abs(float(r["delta_pp"])) for r in hist) < 1e-7
    if os.environ.get("R25_PLAN") == "full":
        assert len(read(tables / "fig3_inputs.csv")) == 24
    prog = read(tables / "progress.csv")
    rows = read(tables / "model_ties.csv")
    cells = read(tables / "score_cells.csv")
    assert (
        len(prog)
        == {"core": 24, "extended": 32, "full": 35}[os.environ.get("R25_PLAN", "core")]
    )
    assert len(rows) == 2 * sum(int(r["finished_splits"]) == 5 for r in prog)
    assert len(cells) == 60 * len(rows)
    w = bootstrap_setup()
    for rec in rows:
        proto = rec["protocol"]
        m = rec["model"]
        c = rec["run"]
        a = np.concatenate([load(private / f"{m}-{c}-{s}.pkl") for s in range(1, 6)])
        q = a[a[:, 1] == int(proto == "cross")]
        assert len(q) == int(rec["probes"]) and int(rec["n_people"]) == 379
        assert int(rec["empty"]) <= int(rec["tied_with_truth"]) <= int(rec["tied_top"])
        assert (
            float(rec["strict"])
            <= float(rec["fractional"]) + 1e-9
            <= float(rec["optimistic"]) + 2e-9
        )
        if m == "fcn":
            d = {
                (int(r["seed"]), r["task"], int(r["repeat"])): r
                for r in read(root / "reference" / "input_cells.csv")
                if r["run"] == c and r["protocol"] == proto
            }
            for r in cells:
                if (r["protocol"], r["model"], r["run"]) != (proto, m, c):
                    continue
                ref = d[int(r["seed"]), r["task"], int(r["repeat"])]
                assert all(r[k] == ref[k] for k in ["probes", "gallery", "empty"])
        # Independent verification of draws 0 and 4999 using direct per-cell weighted means.
        z = boot(q, w)
        for i in [0, 4999]:
            means = []
            for s in range(1, 6):
                for t in range(4):
                    for r in range(3):
                        sub = q[(q[:, 0] == s) & (q[:, 2] == t) & (q[:, 3] == r)]
                        means.append(
                            np.average(sub[:, 8] / sub[:, 7], weights=w[i, sub[:, 4]])
                        )
            assert abs(np.mean(means) * 100 - z[1, i + 1]) < 1e-8
    if (tables / "R25.csv").exists():
        for r in read(tables / "R25.csv"):
            scores = {
                a["model"]: float(a[r["rule"]])
                for a in rows
                if a["run"] == r["run"] and a["protocol"] == r["protocol"]
            }
            assert len(scores) == 4
            assert abs(scores[r["winner"]] - max(scores.values())) < 1e-9
            assert abs(max(scores.values()) - float(r["R25"])) < 1e-9
    print(
        "PASS. Historical R25 42/42. Measured protocol means",
        len(rows),
        "of",
        len(prog) * 2,
        ". Per-cell and participant bootstrap tests passed.",
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        checks()
