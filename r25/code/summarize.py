from lengths import *
from score import collect
from threadpoolctl import threadpool_limits
from scipy.stats import t as student_t

models = ["lda", "ccs", "fcn", "neural"]
standard = ["raw", "down4", "down1", "uniform", "k2", "original", "count", "long_gaps"]
rules = ["optimistic", "fractional", "strict"]
protos = ["within", "cross"]
papername = {"uniform": "k0", "original": "events_kept"}


def metrics(a):
    G, e, m, h, n, hn = a[:, 5:].T
    return np.column_stack(
        [h, h / m, h * (m == 1), m > 1, (m > 1) & (h > 0), e, n > 1, hn / n]
    )


def summary(a):
    z = metrics(a)
    cells = (a[:, 0] - 1) * 12 + a[:, 2] * 3 + a[:, 3]
    by, idx = np.unique(cells, return_inverse=True)
    assert len(by) == 60
    sizes = np.bincount(idx)
    q = np.array([np.bincount(idx, v) / sizes for v in z.T]).T * 100
    a0 = q.mean(0)
    return dict(
        n_people=len(np.unique(a[:, 4])),
        probes=len(a),
        gallery_min=a[:, 5].min(),
        gallery_max=a[:, 5].max(),
        cell_min=sizes.min(),
        cell_max=sizes.max(),
        empty=int(z[:, 5].sum()),
        tied_top=int(z[:, 3].sum()),
        tied_with_truth=int(z[:, 4].sum()),
        nonempty_tied=int(z[:, 3].sum() - z[:, 5].sum()),
        tie_pct=a0[3],
        tie_truth_pct=a0[4],
        optimistic=a0[0],
        fractional=a0[1],
        strict=a0[2],
        optimistic_minus_fractional_pp=a0[0] - a0[1],
        optimistic_minus_strict_pp=a0[0] - a0[2],
        near_abs1e_6_ties=int(z[:, 6].sum()),
        near_fractional_pct=a0[7],
    )


def bootstrap_setup():
    users = sorted(set().union(*(set(split(i)[1]) for i in range(1, 6))))
    w = np.zeros((5000, 414))
    w[:, users] = np.random.default_rng(20261215).multinomial(
        len(users), np.full(len(users), 1 / len(users)), size=5000
    )
    print("unique test participants", len(users), "draws", len(w))
    assert np.all(w.sum(1) == len(users))
    return w


def boot(a, w):
    # Each repeat inside the split-task cell has the same participant multiplicities.
    z = metrics(a)[:, :3]
    ids = ((a[:, 0] - 1) * 4 + a[:, 2]) * 414 + a[:, 4]
    D = np.bincount(ids, minlength=20 * 414).reshape(20, 414)
    for r in range(3):
        assert np.array_equal(
            D, 3 * np.bincount(ids[a[:, 3] == r], minlength=20 * 414).reshape(20, 414)
        )
    V = np.array([np.bincount(ids, v, minlength=20 * 414) for v in z.T]).reshape(
        3, 20, 414
    )
    den = w @ D.T
    assert np.min(den) > 0
    out = np.stack([np.mean((w @ v.T) / den, axis=1) * 100 for v in V])
    p = (V.sum(2) / D.sum(1)).mean(1) * 100
    assert np.allclose(p, [summary(a)[k] for k in rules])
    return np.column_stack([p, out])


def test():
    a = collect(
        [[1, 1, 1], [3, 3, 1], [2, 0, 2], [1, 1, 0], [0, 1, 2]],
        [0, 1, 2],
        [(0, 0), (1, 0), (2, 0), (2, 0), (2, 0)],
        0,
        "within",
        0,
        [1, 0, 0, 0, 0],
        1,
        "test",
    )
    assert np.allclose(
        metrics(a)[:, :3],
        [[1, 1 / 3, 0], [1, 0.5, 0], [1, 0.5, 0], [0, 0, 0], [1, 1, 1]],
    )
    assert np.allclose(metrics(a)[:, 3:5], [[1, 1], [1, 1], [1, 1], [1, 0], [0, 0]])


def archived():
    srcrows = read(audit / "timing.csv")
    cells = read(audit / "clock_cells.csv")
    old = {
        (r["protocol"], r["schedule"]): r for r in read(audit / "clock_sensitivity.csv")
    }

    def key(r):
        return (r["protocol"], r["seed"], r["group"], r["repeat"], r["schedule"])

    counts = {key(r): r for r in cells}
    d = defaultdict(list)
    output = []
    for r in srcrows:
        r["schedule"] = {"canonical": "uniform", "canonical_events": "original"}.get(
            r["method"], "long_gaps" if float(r["strength"]) == 50 else "count"
        )
        b = counts[key(r)]
        g, n, e = int(b["gallery"]), int(b["probes"]), int(b["empty"])
        assert int(r["probes"]) == n
        t = float(r["top1"])
        assert t * n + 1e-6 >= e
        d[r["protocol"], r["schedule"]].append(
            [n, e, t, t - e / n * (1 - 1 / g), t - e / n]
        )
    for (p, c), lst in d.items():
        a = np.array(lst)
        assert len(lst) == 60
        v = a.mean(0) * 100
        assert abs(v[3] - float(old[p, c]["empty_adjusted"])) < 1e-8
        output.append(
            dict(
                protocol=p.split("-")[1],
                schedule=c,
                probes=int(a[:, 0].sum()),
                empty=int(a[:, 1].sum()),
                saved_optimistic_pct=v[2],
                empty_only_fractional_pct=v[3],
                empty_only_zero_pct=v[4],
                general_ties="unknown",
            )
        )
    write("historical_empty_only.csv", output)


def main():
    test()
    archived()
    w = bootstrap_setup()
    allrows = []
    cells = []
    casts = {}
    intervals = []
    highest = []
    scope = []
    split_values = {}
    split_table = []
    selected = os.environ.get("R25_PLAN", "core")
    todo = standard[:6] if selected == "core" else standard
    for m in models:
        for c in conditions if m == "fcn" and selected == "full" else todo:
            files = [private / f"{m}-{c}-{i}.pkl" for i in range(1, 6)]
            complete = sum(p.exists() for p in files)
            scope.append(
                dict(model=m, run=c, finished_splits=complete, required_splits=5)
            )
            if complete < 5:
                continue
            a = np.concatenate([load(p) for p in files])
            assert (a[:, 7] >= 1).all() and (a[:, 7] <= a[:, 5]).all()
            for j, proto in enumerate(protos):
                q = a[a[:, 1] == j]
                h = summary(q)
                if m == "fcn":
                    assert h["probes"] == [9576, 9864][j]
                    b = [
                        r
                        for r in read(root / "reference" / "input_cells.csv")
                        if r["protocol"] == proto and r["run"] == c
                    ]
                    assert h["empty"] == sum(int(r["empty"]) for r in b)
                if proto == "within":
                    assert h["probes"] == 9576
                allrows.append(dict(protocol=proto, model=m, run=c, **h))
                casts[proto, m, c] = boot(q, w)
                idx = (q[:, 0] - 1) * 12 + q[:, 2] * 3 + q[:, 3]
                split_table_start = len(cells)
                for i in range(60):
                    a1 = q[idx == i]
                    zz = metrics(a1)
                    avg = zz.mean(0) * 100
                    cells.append(
                        dict(
                            protocol=proto,
                            model=m,
                            run=c,
                            seed=i // 12 + 1,
                            task=tasks[(i % 12) // 3],
                            repeat=i % 3,
                            gallery=a1[0, 5],
                            probes=len(a1),
                            empty=int(zz[:, 5].sum()),
                            tied_top=int(zz[:, 3].sum()),
                            tied_with_truth=int(zz[:, 4].sum()),
                            optimistic=avg[0],
                            fractional=avg[1],
                            strict=avg[2],
                        )
                    )
                for rule in rules:
                    bysplit = (
                        np.array([row[rule] for row in cells[split_table_start:]])
                        .reshape(5, 12)
                        .mean(1)
                    )
                    assert np.isclose(bysplit.mean(), h[rule])
                    split_values[proto, m, c, rule] = bysplit
                    for seed, v in enumerate(bysplit, 1):
                        split_table.append(
                            dict(
                                protocol=proto,
                                model=m,
                                run=c,
                                rule=rule,
                                seed=seed,
                                top1_pct=v,
                            )
                        )
    if split_table:
        write("model_by_split.csv", split_table)
    write("progress.csv", scope)
    if not allrows:
        return
    write("model_ties.csv", allrows)
    write("score_cells.csv", cells)
    lookup = {(r["protocol"], r["model"], r["run"]): r for r in allrows}
    paper = {r["condition"]: r for r in read(audit / "scorecard.csv")}
    for proto in protos:
        for c in standard:
            if not all((proto, m, c) in casts for m in models):
                continue
            stacked = np.stack([casts[proto, m, c] for m in models])
            mx = stacked.max(0)
            casts[proto, "R25", c] = mx
            for j, rule in enumerate(rules):
                best = int(np.argmax(stacked[:, j, 0]))
                lo, hi = np.percentile(mx[j, 1:], [2.5, 97.5])
                old = paper.get(papername.get(c, c), {}).get("R_" + proto, "")
                highest.append(
                    dict(
                        protocol=proto,
                        run=c,
                        rule=rule,
                        winner=models[best],
                        R25=mx[j, 0],
                        participant_lo95=lo,
                        participant_hi95=hi,
                        split_t_halfwidth_pp=student_t.ppf(0.975, 4)
                        * split_values[proto, models[best], c, rule].std(ddof=1)
                        / np.sqrt(5),
                        optimistic_minus_rule_pp=mx[0, 0] - mx[j, 0],
                        winner_boot_pct=100
                        * np.mean(np.argmax(stacked[:, j, 1:], axis=0) == best),
                        paper_R25_optimistic=old,
                        delta_vs_paper_pp=mx[j, 0] - float(old) if old != "" else "",
                    )
                )

    def interval(p, m, label, b, r="fractional"):
        lo, hi = np.percentile(b[1:], [2.5, 97.5])
        intervals.append(
            dict(
                protocol=p,
                model=m,
                comparison=label,
                rule=r,
                delta_pp=b[0],
                low95_pp=lo,
                high95_pp=hi,
                replicates=len(b) - 1,
            )
        )

    for (p, m, c), v in list(casts.items()):
        interval(
            p, m, c + ":optimistic-fractional", v[0] - v[1], "optimistic-fractional"
        )
    for p in protos:
        for m in models + ["R25"]:
            for a, b in [
                ("original", "uniform"),
                ("down4", "k2"),
                ("raw", "down4"),
                ("original_n", "uniform"),
                ("original", "original_n"),
                ("count_i", "count"),
                ("long_gaps_i", "long_gaps"),
            ]:
                if (p, m, a) in casts and (p, m, b) in casts:
                    interval(p, m, a + "-" + b, casts[p, m, a][1] - casts[p, m, b][1])
    fig = []
    inputs = read(tables / "fig3_inputs.csv") if selected == "full" else []
    for row in inputs:
        p = row["protocol"]
        c = row["run"]
        pol = row["policy"]
        j = names.index(row["schedule"])
        prev = policy[pol][j - 1] if j else None
        values = {
            k: ""
            for k in [
                "tie_pct",
                "tie_truth_pct",
                "optimistic",
                "fractional",
                "strict",
                "lo95",
                "hi95",
                "step_pp",
                "step_lo95",
                "step_hi95",
            ]
        }
        if (p, "fcn", c) in casts:
            h = lookup[p, "fcn", c]
            v = casts[p, "fcn", c][1]
            for k in list(values)[:5]:
                values[k] = h[k]
            values["lo95"], values["hi95"] = np.percentile(v[1:], [2.5, 97.5])
            if prev and (p, "fcn", prev) in casts:
                change = v - casts[p, "fcn", prev][1]
                values["step_pp"] = change[0]
                values["step_lo95"], values["step_hi95"] = np.percentile(
                    change[1:], [2.5, 97.5]
                )
        fig.append(dict(**row, **values))
    if fig:
        write("fig3c.csv", fig)
    write("paired_5000.csv", intervals)
    if highest:
        write("R25.csv", highest)
        assert len(highest) == 6 * sum(
            all(("within", m, c) in casts for m in models) for c in todo
        )
    print(
        "complete model-protocol means",
        len(allrows),
        "R25 rows",
        len(highest),
        "intervals",
        len(intervals),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
