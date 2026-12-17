"""Tables and checks using the original R25 paired participant resampling scheme."""

import csv
import json
import zipfile

import base as b
import numpy as np
import summarize as sm
from analysis import CORE, SCALES, SEEDS, SHARED


def write(path, rows):
    assert rows
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def progress(cache, folder):
    rows = []
    for stage, tag in [("2_lda", "scale"), ("3_cross", "matched")]:
        for c in CORE:
            n = sum((cache / f"{tag}-{c}-{s}.pkl").is_file() for s in SEEDS)
            rows.append({"stage": stage, "run": c, "completed": n, "required": 5})
    write(folder / "progress_extra.csv", rows)
    return sum(row["completed"] for row in rows)


def stats(v):
    assert len(v) == 5001 and np.isfinite(v).all()
    low, high = np.percentile(v[1:], [2.5, 97.5])
    return float(v[0]), float(low), float(high)


def delta(rec, a, b):
    d, lo, hi = stats(a - b)
    return dict(**rec, delta_pp=d, lo95_pp=lo, hi95_pp=hi, replicates=5000)


def check_one(a, weights, v):
    assert len(a) > 0 and np.all((a[:, 7] >= 1) & (a[:, 7] <= a[:, 5]))
    assert np.all((a[:, 8] == 0) | (a[:, 8] == 1))
    assert np.all(a[a[:, 6] == 1, 7] == a[a[:, 6] == 1, 5])
    assert np.all((a[:, 4] >= 0) & (a[:, 4] < 414))
    cell = (a[:, 0] - 1) * 12 + a[:, 2] * 3 + a[:, 3]
    assert np.array_equal(np.unique(cell), np.arange(60))
    # Direct 60-cell averages independent of the merged-repeat bootstrap routine.
    for k in (0, 4999):
        w = weights[k, a[:, 4]]
        score = a[:, 8] / a[:, 7]
        avg = (np.bincount(cell, w * score) / np.bincount(cell, w)).mean() * 100
        assert np.isclose(avg, v[1, k + 1], atol=1e-8, rtol=0)


def report(cache, folder, legacy, base_tables):
    assert progress(cache, folder) == 60, "Incomplete sensitivity splits. Resume --run."
    w = sm.bootstrap_setup()
    step1 = {
        (r["run"], r["protocol"], r["rule"]): r for r in b.read(base_tables / "R25.csv")
    }
    summ, modelsout, pairs, contrast, meta_rows, scale_rows = [], [], [], [], [], []
    digests = {}
    store = {}
    for c in CORE:
        raw = [b.load(cache / f"scale-{c}-{s}.pkl") for s in SEEDS]
        aligned = [b.load(cache / f"matched-{c}-{s}.pkl") for s in SEEDS]
        for seed, (_, cells, identity) in zip(SEEDS, aligned):
            assert digests.setdefault(seed, identity) == identity, (
                "input mismatch",
                c,
                seed,
            )
            assert len(cells) == 24
            meta_rows.extend(cells)
        for _, a in raw:
            assert len(a) == 8 and all(
                v["gallery_probe_overlap"] == v["development_eval_overlap"] == 0
                for v in a
            )
            scale_rows.extend(a)
        for j, p in enumerate(sm.protos):
            print("Paired checks:", c, p, flush=True)

            def select(a, j=j):
                return a[a[:, 1] == j]

            legacy_scores = {
                m: select(
                    np.concatenate([b.load(legacy / f"{m}-{c}-{s}.pkl") for s in SEEDS])
                )
                for m in sm.models
            }

            def vector(arr):
                a = sm.boot(arr, w)
                check_one(arr, w, a)
                return a

            def put(scope, variant, data, vec, c=c, p=p):
                stack = np.stack([vec[m] for m in sm.models])
                mx = stack.max(axis=0)
                assert (
                    np.all((mx >= -1e-8) & (mx <= 100 + 1e-8))
                    and np.all(mx[0] + 1e-9 >= mx[1])
                    and np.all(mx[1] + 1e-9 >= mx[2])
                )
                store[scope, variant, c, p] = dict(**vec, R25=mx)
                for m in sm.models:
                    d = sm.summary(data[m])
                    v, l, h = stats(vec[m][1])
                    assert abs(v - d["fractional"]) < 1e-8
                    modelsout.append(
                        dict(
                            stage=scope,
                            variant=variant,
                            run=c,
                            protocol=p,
                            model=m,
                            **d,
                            fractional_lo95=l,
                            fractional_hi95=h,
                        )
                    )
                for j0, rule in enumerate(sm.rules):
                    winner = sm.models[int(np.argmax(stack[:, j0, 0]))]
                    v, l, h = stats(mx[j0])
                    if scope == "base":
                        row = step1[c, p, rule]
                        assert row["winner"] == winner
                        assert np.allclose(
                            [v, l, h],
                            [
                                float(row[x])
                                for x in ("R25", "participant_lo95", "participant_hi95")
                            ],
                            atol=1e-7,
                            rtol=0,
                        )
                    summ.append(
                        {
                            "stage": scope,
                            "variant": variant,
                            "run": c,
                            "protocol": p,
                            "rule": rule,
                            "winner": winner,
                            "R25_pct": v,
                            "participant_lo95": l,
                            "participant_hi95": h,
                            "winner_boot_pct": 100
                            * np.mean(
                                np.argmax(stack[:, j0, 1:], 0)
                                == sm.models.index(winner)
                            ),
                        }
                    )

            ref = {m: vector(a) for m, a in legacy_scores.items()}
            put("base", "legacy", legacy_scores, ref)

            def compare(stage, mode, refstage, refmode, names, c=c, p=p):
                x = store[stage, mode, c, p]
                y = store[refstage, refmode, c, p]
                for who in names:
                    for nr, rule in enumerate(sm.rules):
                        key = {
                            "stage": stage,
                            "run": c,
                            "protocol": p,
                            "model": who,
                            "rule": rule,
                            "left": mode,
                            "right": refmode,
                            "left_pct": x[who][nr, 0],
                            "right_pct": y[who][nr, 0],
                        }
                        pairs.append(delta(key, x[who][nr], y[who][nr]))

            for mode in SCALES:
                if mode == "development_source" and not j:
                    continue
                a = select(np.concatenate([rec[0][mode] for rec in raw]))
                assert np.array_equal(a[:, :7], legacy_scores["lda"][:, :7])
                put("lda", mode, dict(legacy_scores, lda=a), dict(ref, lda=vector(a)))
                compare("lda", mode, "base", "legacy", ["lda", "R25"])
            compare(
                "lda",
                "gallery",
                "lda",
                "development_source" if j else "development",
                ["lda", "R25"],
            )
            if j:
                for mode in SHARED:
                    scores = {
                        m: np.concatenate([a[0][mode][m] for a in aligned])
                        for m in sm.models
                    }
                    assert all(
                        np.array_equal(a[:, :6], scores["lda"][:, :6])
                        for a in scores.values()
                    )
                    assert (scores["lda"][:, 1] == 1).all()
                    rr = [r for rec in aligned for r in rec[1] if r["policy"] == mode]
                    assert len(rr) == 60
                    for r in rr:
                        a = scores["fcn"]
                        z = a[
                            (a[:, 0] == r["seed"])
                            & (a[:, 2] == b.tasks.index(r["task"]))
                            & (a[:, 3] == r["repeat"])
                        ]
                        assert len(z) == r["probes"] and np.all(
                            z[:, 5] == r["candidates"]
                        )
                        assert (
                            len(set(z[:, 4])) == r["authors"]
                            and z[:, 6].sum() == r["fcn_empty"]
                        )
                        assert 5 <= r["min_k"] <= r["max_k"] <= 25
                    put(
                        "matched",
                        mode,
                        scores,
                        {m: vector(v) for m, v in scores.items()},
                    )
                    compare("matched", mode, "base", "legacy", sm.models + ["R25"])
                compare("matched", SHARED[1], "matched", SHARED[0], sm.models + ["R25"])
    for stage, mode, c, p in store:
        if c != "raw":
            continue
        for u, v in [("down4", "k2"), ("original", "uniform"), ("raw", "down4")]:
            left = store[stage, mode, u, p]
            right = store[stage, mode, v, p]
            for m in sm.models + ["R25"]:
                contrast.append(
                    delta(
                        {
                            "stage": stage,
                            "variant": mode,
                            "protocol": p,
                            "model": m,
                            "rule": "fractional",
                            "left": u,
                            "right": v,
                            "left_pct": left[m][1, 0],
                            "right_pct": right[m][1, 0],
                        },
                        left[m][1],
                        right[m][1],
                    )
                )
    assert (
        len(summ) == 162
        and len(modelsout) == 216
        and len(pairs) == 522
        and len(contrast) == 135
    )
    assert len(meta_rows) == 720 and len(scale_rows) == 240 and len(digests) == 5
    write(folder / "sensitivity_R25.csv", summ)
    write(folder / "sensitivity_models.csv", modelsout)
    write(folder / "lda_paired.csv", [r for r in pairs if r["stage"] == "lda"])
    write(folder / "cross_paired.csv", [r for r in pairs if r["stage"] == "matched"])
    write(folder / "defense_contrasts.csv", contrast)
    write(folder / "matched_cells.csv", meta_rows)
    write(folder / "scaler_sources.csv", scale_rows)
    coverage = b.load(cache / "coverage.pkl")
    assert len(coverage) == 6 and len({r["common_all_six"] for r in coverage}) == 1
    write(folder / "common_eligibility.csv", coverage)
    make_brief(folder, summ, pairs, contrast, coverage)
    (folder / "checks.txt").write_text(
        "PASS | Six conditions, 5 seeds each. Original four-model R25 and 95% intervals checked for 36 rows.\n"
        "PASS | LDA eligibility matched legacy. Gallery and development fit rows isolated from probes.\n"
        "PASS | Trial index plans identical across six conditions for each of 5 splits. Four models share each plan.\n"
        "PASS | 720 matched cells. 60 equally weighted cells per estimate. Two participant resamples independently checked.\n"
        "PASS | 162 R25 rows, 216 model rows, 522 paired differences, 135 defense contrasts.\n",
        encoding="utf-8",
    )


def make_brief(folder, summ, pairs, contrast, coverage):
    rows = [
        "# 데스크톱 실행 결과",
        "",
        "네 모델의 평균 중 최댓값을 매 재표집에서 다시 선택했다. 각 비교는 왼쪽에서 오른쪽을 뺀 값이다.",
        "공동 1위는 분할 배점했다. 구간은 학습 모형과 등록 자료를 고정한 참가자 5,000회 쌍체 재표집의 95% 백분위 구간이다.",
        f"공통으로 사용 가능한 이동은 {coverage[0]['source']:,}개 중 {coverage[0]['common_all_six']:,}개다.",
        "",
        "## 1. 기존 방식의 R₂₅",
        "",
        "|조건|프로토콜|모델|R₂₅ % [95% 구간]|",
        "|---|---|---|---:|",
    ]
    for r in summ:
        if r["rule"] == "fractional" and r["stage"] == "base":
            rows.append(
                f"|{r['run']}|{r['protocol']}|{r['winner']}|{r['R25_pct']:.2f} [{r['participant_lo95']:.2f}, {r['participant_hi95']:.2f}]|"
            )
    for name, q in [
        ("2. LDA 표준화 범위", [v for v in pairs if v["stage"] == "lda"]),
        (
            "3. 과제 간 프로브 통일",
            [v for v in pairs if v["stage"] == "matched" and v["model"] == "R25"],
        ),
    ]:
        rows += [
            "",
            "## " + name,
            "",
            "|조건|프로토콜|대상|비교|변화 %p [95% 구간]|",
            "|---|---|---|---|---:|",
        ]
        for r in q:
            if r["rule"] == "fractional":
                rows.append(
                    f"|{r['run']}|{r['protocol']}|{r['model']}|{r['left']} − {r['right']}|{r['delta_pp']:+.2f} [{r['lo95_pp']:.2f}, {r['hi95_pp']:.2f}]|"
                )
    rows += [
        "",
        "## 4. 4 Hz와 K=2의 R₂₅ 차이",
        "",
        "|방식|프로토콜|4 Hz − K=2 %p [95% 구간]|",
        "|---|---|---:|",
    ]
    for r in contrast:
        if r["model"] == "R25" and r["left"] == "down4":
            rows.append(
                f"|{r['variant']}|{r['protocol']}|{r['delta_pp']:+.2f} [{r['lo95_pp']:.2f}, {r['hi95_pp']:.2f}]|"
            )
    rows += [
        "",
        "legacy 대비 공통 프로브 차이에는 적격성, 추출과 등록 구성이 함께 바뀐 영향이 포함된다.",
        "두 공통 방식은 동일 후보와 등록 이동에서 블록 구성 규칙을 달리한다. 구간은 각각의 탐색적 비교에 해당한다.",
        "나머지 15개 원고 조건은 이 표의 새 결과에 포함하지 않았다.",
    ]
    (folder / "REPORT_KO.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def share(root, old, folder):
    allowed = [
        "R25",
        "model_ties",
        "score_cells",
        "model_by_split",
        "paired_5000",
        "progress",
        "historical_empty_only",
    ]
    if (
        json.loads((old / "run_manifest.json").read_text(encoding="utf-8"))["plan"]
        == "full"
    ):
        allowed.extend(["fig3c", "fig3_inputs", "input_cells"])
    extra = [
        "progress_extra",
        "sensitivity_R25",
        "sensitivity_models",
        "lda_paired",
        "cross_paired",
        "defense_contrasts",
        "matched_cells",
        "scaler_sources",
        "common_eligibility",
    ]
    assert (folder / "checks.txt").read_text(encoding="utf-8").startswith("PASS")
    dest = root / "RESULTS_FOR_PAPER.zip"
    tmp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name in allowed:
            z.write(old / "tables" / (name + ".csv"), "01_R25/" + name + ".csv")
        z.write(old / "run_manifest.json", "01_R25/run_manifest.json")
        for name in extra:
            z.write(folder / (name + ".csv"), "02_03_checks/" + name + ".csv")
        z.write(folder / "checks.txt", "02_03_checks/checks.txt")
        z.write(folder / "REPORT_KO.md", "REPORT_KO.md")
        z.write(root / "validation_manifest.json", "validation_manifest.json")
        z.write(root / "METHODS_KO.md", "METHODS_KO.md")
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    tmp.replace(dest)
