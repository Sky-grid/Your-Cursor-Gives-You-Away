"""Synthetic unit and integration checks. No research files or full model training."""

import os
import sys
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

os.environ["DEVICE"] = "cpu"
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parent
sys.path[:0] = [str(root / "validation"), str(root / "code")]
import analysis as a
import base as b
import classic
import deep
import numpy as np
import report
import summarize as sm
import torch
from threadpoolctl import threadpool_limits


def small_evaluation(tmp):
    rng = np.random.default_rng(246)
    train, test = b.split(1)
    users = train[:4] + test[:5]
    meta = []
    moves = []
    targets = []
    for u in users:
        for task in range(4):
            for block in (0, 1):
                n = (
                    4
                    if u == test[0] and block == 0
                    else (17 if block or u == test[2] else 8)
                )
                for j in range(n):
                    meta.append((u, task, block, j))
                    n0 = 9 + j % 5
                    t = np.arange(n0, dtype=float) * 16
                    x = np.linspace(0, 100, n0) + rng.normal(size=n0)
                    y = rng.normal(0, 5, n0)
                    moves.append((t, x, y))
                    targets.append(
                        (np.array([0.0, 0.0]), np.array([100.0, 0.0]), 100.0)
                    )
    meta = np.asarray(meta)
    order = np.arange(414)
    raw = a.raw_features(moves, targets, "raw")
    ok = np.isfinite(raw).all(1)
    assert ok.all()
    z = a.by_task(raw, meta, ok)
    use = np.isin(meta[:, 0], train)
    only = a.by_task(raw, meta, ok, train)
    altered = raw.copy()
    altered[~use] += 1e4
    assert np.array_equal(only[use], a.by_task(altered, meta, ok, train)[use])
    assert not np.allclose(z[use], a.by_task(altered, meta, ok)[use])
    ref = []

    def keep(model, c, seed, rows):
        ref.append(np.concatenate(rows).astype("int32"))

    with patch.object(classic, "save_result", side_effect=keep):
        classic.classical("lda", "raw", 1, meta, order, z, b.parts(meta, ok), [])
    variants, checks = a.scaling_checks(raw, meta, order, 1, "raw", ref[0])
    assert len(checks) == 8 and len(variants) == 3
    assert np.all(variants["development_source"][:, 1] == 1)
    assert all(r["gallery_probe_overlap"] == 0 for r in checks)
    for n, net in [("fcn", deep.Fcn(248)), ("neural", deep.Encoder())]:
        torch.save(net.state_dict(), tmp / f"{n}-raw-1.pt")
    fcn, enc = a.eval_models(tmp, "raw", 1)
    x, l = deep.encoder_data(moves, "raw")
    mask = ok & (l > 0)
    mask[7::131] = False
    groups = b.parts(meta, mask)
    zz = a.neural_vectors(enc, x, l, np.flatnonzero(mask & ~use))
    metrics = [classic.angle_metrics(*v) for v in moves]
    diffs, _ = b.fcn_data("raw", moves)
    scaler = classic.StandardScaler().fit(
        classic.blocks_of(np.flatnonzero(use), metrics, rng)
    )
    out, rows, h = a.aligned_scores(
        meta,
        order,
        mask,
        groups,
        1,
        "raw",
        z,
        metrics,
        diffs,
        zz,
        fcn,
        scaler,
        {"C": 1, "gamma": "scale"},
    )
    assert len(rows) == 24 and len(h) == 64
    assert len(out[a.SHARED[0]]["fcn"]) > len(out[a.SHARED[1]]["fcn"])
    assert sum(r["fcn_empty"] for r in rows) > 0
    assert max(r["max_k"] for r in rows) == 25
    for models in out.values():
        for arr in models.values():
            assert np.array_equal(arr[:, :6], models["fcn"][:, :6])
            assert np.isfinite(arr).all()
    print(
        "PASS synthetic features, train isolation, gallery isolation, shared indices, all four scorers and empty-block paths."
    )


def fake_rows(seed, p, n, which):
    ids = np.asarray(b.split(seed)[1])
    rec = []
    for task in range(4):
        for r in range(3):
            for j, u in enumerate(ids[:n]):
                hit = (j + task + r + which) % 5 < 2
                tie = 2 if (j + which) % 13 == 0 else 1
                rec.append((seed, p, task, r, u, 166, 0, tie, int(hit), tie, int(hit)))
    return np.array(rec, np.int32)


def mock_report(tmp):
    old = tmp / "old"
    cache = tmp / "private_extra"
    folder = tmp / "sensitivity_tables"
    legacy = old / "private"
    tabs = old / "tables"
    for path in [cache, folder, legacy, tabs]:
        path.mkdir(parents=True)
    (old / "run_manifest.json").write_text('{"plan":"core"}')
    (tmp / "validation_manifest.json").write_text("{}")
    (tmp / "METHODS_KO.md").write_text("SYNTHETIC", encoding="utf-8")
    for name in [
        "model_ties",
        "score_cells",
        "model_by_split",
        "paired_5000",
        "progress",
        "historical_empty_only",
    ]:
        (tabs / (name + ".csv")).write_text("fake\n")
    (old / "private/DO_NOT_SHARE.txt").write_text("No")
    (tabs / "not_on_allowlist.csv").write_text("No")
    weights = sm.bootstrap_setup()
    expected = []
    coverage = []
    for c in a.CORE:
        coverage.append({"run": c, "common_all_six": 150, "source": 200})
        base = {}
        for k, m in enumerate(sm.models):
            base[m] = []
            for seed in a.SEEDS:
                q = np.vstack(
                    [
                        fake_rows(seed, 0, 80, k),
                        fake_rows(seed, 1, 80 if m == "fcn" else 110, k),
                    ]
                )
                base[m].append(q)
                b.store(legacy / f"{m}-{c}-{seed}.pkl", q)
        for seed in a.SEEDS:
            scaled = {v: base["lda"][seed - 1] for v in a.SCALES}
            audit = [
                {"gallery_probe_overlap": 0, "development_eval_overlap": 0}
                for _ in range(8)
            ]
            b.store(cache / f"scale-{c}-{seed}.pkl", (scaled, audit))
            cells = []
            out = {}
            for mode, n in zip(a.SHARED, [90, 70]):
                out[mode] = {
                    m: fake_rows(seed, 1, n, k) for k, m in enumerate(sm.models)
                }
                for task in b.tasks:
                    for r in range(3):
                        cells.append(
                            {
                                "run": c,
                                "policy": mode,
                                "seed": seed,
                                "task": task,
                                "repeat": r,
                                "probes": n,
                                "candidates": 166,
                                "authors": n,
                                "fcn_empty": 0,
                                "min_k": 5,
                                "max_k": 25,
                            }
                        )
            b.store(cache / f"matched-{c}-{seed}.pkl", (out, cells, "same" + str(seed)))
        for j, p in enumerate(sm.protos):
            casts = []
            for m in sm.models:
                q = np.concatenate(base[m])
                casts.append(sm.boot(q[q[:, 1] == j], weights))
            for i, rule in enumerate(sm.rules):
                scores = np.stack([x[i] for x in casts])
                v, l, h = report.stats(np.max(scores, axis=0))
                assert len(set(np.argmax(scores[:, 1:], axis=0))) > 1
                expected.append(
                    {
                        "run": c,
                        "protocol": p,
                        "rule": rule,
                        "R25": v,
                        "participant_lo95": l,
                        "participant_hi95": h,
                        "winner": sm.models[np.argmax(scores[:, 0])],
                    }
                )
    report.write(tabs / "R25.csv", expected)
    b.store(cache / "coverage.pkl", coverage)
    path = cache / "matched-raw-1.pkl"
    path.rename(cache / "incomplete.bin")
    assert report.progress(cache, folder) == 59
    try:
        report.report(cache, folder, legacy, tabs)
    except AssertionError as e:
        assert "Incomplete" in str(e)
    else:
        raise AssertionError("Incomplete run accepted")
    (cache / "incomplete.bin").rename(path)
    report.report(cache, folder, legacy, tabs)
    assert all(float(r["delta_pp"]) == 0 for r in b.read(folder / "lda_paired.csv"))
    report.share(tmp, old, folder)
    with zipfile.ZipFile(tmp / "RESULTS_FOR_PAPER.zip") as z:
        assert len(z.namelist()) == 21 and "REPORT_KO.md" in z.namelist()
        assert not any(
            "private" in f
            or f.endswith((".pkl", ".pt", ".npy"))
            or "not_on_allowlist" in f
            for f in z.namelist()
        )
    print(
        "PASS 5,000 paired resamples, draw-wise winner selection, 162 sensitivity rows, missing split rejection and aggregate-only ZIP."
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not use -O.")
    with tempfile.TemporaryDirectory() as t, threadpool_limits(limits=1):
        torch.manual_seed(43)
        small_evaluation(Path(t))
        mock_report(Path(t))
    print("ADDITIONAL TESTS PASSED. Synthetic data removed.")
