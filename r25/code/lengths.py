from base import *

policy = {
    "legacy": ["uniform", "count", "long_gaps", "original"],
    "none": ["uniform", "count", "long_gaps", "original_n"],
    "conditional": ["uniform", "count_i", "long_gaps_i", "original"],
}
names = policy["legacy"]


def work():
    meta, order, moves, _ = load(private / "source.pkl")
    groups = parts(meta)
    records = []
    cells = []
    inputs = {}
    rates = {}
    for c in conditions:
        dif, flags = fcn_data(c, moves)
        lengths = np.array(list(map(len, dif)))
        del dif
        print(c, len(lengths), flags.sum(), flush=True)
        inputs[c] = lengths
        rates[c] = flags
    L = np.column_stack([inputs[c] for c in conditions])
    F = np.column_stack([rates[c] for c in conditions])
    store(private / "lengths.pkl", (L, F))
    for seed in range(1, 6):
        for proto, t, gal, keys, draws in design(groups, order, seed):
            for rep, draw in enumerate(draws):
                v = np.stack([L[ix].sum(0) for ix in draw])
                mx = np.stack(
                    [
                        np.sort(
                            L[
                                np.concatenate(
                                    [
                                        groups[u, t, b]
                                        for b in ([1] if proto == "within" else [0, 1])
                                        if (u, t, b) in groups
                                    ]
                                )
                            ],
                            axis=0,
                        )[-25:].sum(0)
                        for u, j in keys
                    ]
                )
                mn = np.stack(
                    [
                        np.sort(
                            L[
                                np.concatenate(
                                    [
                                        groups[u, t, b]
                                        for b in ([1] if proto == "within" else [0, 1])
                                        if (u, t, b) in groups
                                    ]
                                )
                            ],
                            axis=0,
                        )[:25].sum(0)
                        for u, j in keys
                    ]
                )
                flags = F[np.concatenate(draw)].sum(0)
                windows = sum(map(len, draw))
                for j, c in enumerate(conditions):
                    a = v[:, j]
                    record = dict(
                        protocol=proto,
                        seed=seed,
                        task=tasks[t],
                        repeat=rep,
                        run=c,
                        gallery=len(gal),
                        probes=len(keys),
                        empty=int((a < 128).sum()),
                        always_empty=int((mx[:, j] < 128).sum()),
                        could_be_empty=int((mn[:, j] < 128).sum()),
                        probe_windows=windows,
                        interpolated_probe_windows=flags[j],
                        total_diffs=a.sum(),
                        blocks=(a // 128).sum(),
                        tail=(a % 128).sum(),
                    )
                    cells.append(record)
                    records.append((proto, c, a))
    write("input_cells.csv", cells)
    historic = {
        (
            "findlater-" + r["protocol"],
            str(r["seed"]),
            r["task"],
            str(r["repeat"]),
            r["run"],
        ): r
        for r in cells
        if r["run"] in names
    }
    assert len(historic) == 480
    for v in read(audit / "clock_cells.csv"):
        h = historic[
            tuple(v[n] for n in ["protocol", "seed", "group", "repeat", "schedule"])
        ]
        for field in ["gallery", "probes", "empty", "always_empty", "could_be_empty"]:
            assert int(v[field]) == h[field], (v, h)
    print("480 historical cells matched", flush=True)
    out = []
    for proto in ["within", "cross"]:
        for p, runs in policy.items():
            for name, c in zip(names, runs):
                a = np.concatenate(
                    [v for pr, cond, v in records if pr == proto and cond == c]
                )
                b = [r for r in cells if r["protocol"] == proto and r["run"] == c]
                assert (a // 128).sum() * 128 + (a % 128).sum() == a.sum()
                out.append(
                    dict(
                        protocol=proto,
                        policy=p,
                        schedule=name,
                        run=c,
                        source_windows=len(meta),
                        interpolated_windows=rates[c].sum(),
                        interpolation_pct=rates[c].mean() * 100,
                        probe_interp_pct=100
                        * sum(q["interpolated_probe_windows"] for q in b)
                        / sum(q["probe_windows"] for q in b),
                        gallery_min=min(q["gallery"] for q in b),
                        gallery_max=max(q["gallery"] for q in b),
                        probes=len(a),
                        empty=(a < 128).sum(),
                        empty_pct=100 * np.mean(a < 128),
                        always_empty=sum(q["always_empty"] for q in b),
                        could_be_empty=sum(q["could_be_empty"] for q in b),
                        median_diffs=np.median(a),
                        median_blocks=np.median(a // 128),
                        total_blocks=(a // 128).sum(),
                        diffs_total=a.sum(),
                        tail_diffs=(a % 128).sum(),
                        tail_pct=100 * (a % 128).sum() / a.sum(),
                    )
                )
    for r in read(audit / "clock_inputs.csv"):
        row = next(
            v
            for v in out
            if v["policy"] == "legacy"
            and v["schedule"] == r["schedule"]
            and "findlater-" + v["protocol"] == r["protocol"]
        )
        for k in [
            "probes",
            "empty",
            "diffs_total",
            "tail_diffs",
            "median_diffs",
            "median_blocks",
            "interpolated_windows",
        ]:
            assert float(r[k]) == row[k], (k, r[k], row[k])
    write("fig3_inputs.csv", out)
    print("length totals and tails verified")


if __name__ == "__main__":
    work()
