"""Paired sensitivity checks on local, completed R25 runs. No deep training."""

import copy
import hashlib

import base as b
import classic as cl
import deep
import numpy as np
import summarize as sm
import torch
from score import collect

CORE = tuple(sm.standard[:6])
SEEDS = range(1, 6)
SHARED = ("same_split_blocks", "same_pooled_blocks")
SCALES = ("development", "gallery", "development_source")


def scale(X, reference):
    """Fit on the supplied indices only. Match the original ddof, constant rule and clip."""
    assert len(reference) >= 2
    A = X[reference]
    assert np.isfinite(A).all()
    sd = A.std(axis=0, ddof=1)
    sd[sd == 0] = 1
    return np.clip((X - A.mean(axis=0)) / sd, -6, 6)


def by_task(X, meta, ok, train=None):
    ref = ok if train is None else ok & np.isin(meta[:, 0], train)
    out = np.full_like(X, np.nan)
    for t in range(4):
        mask = meta[:, 1] == t
        rows = np.flatnonzero(mask & ok)
        fitted = np.flatnonzero(mask & ref)
        if train is not None:
            assert np.isin(meta[fitted, 0], train).all()
        out[rows] = scale(X, fitted)[rows]
    return out


def design_indices(gal):
    rows = [np.concatenate(g) for g in gal.values()]
    return np.concatenate(rows), np.repeat(list(gal), list(map(len, rows)))


def fit_lda(X, gal):
    ix, labels = design_indices(gal)
    return cl.LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
        X[ix], labels
    )


def lda_scores(X, fit, sample):
    logp = fit.predict_log_proba(X[np.concatenate(sample)])
    return [
        v.mean(axis=0) for v in np.split(logp, np.cumsum(list(map(len, sample)))[:-1])
    ]


def cell_scores(scores, users, keys, r, p, task, seed, c, empty=None):
    if empty is None:
        empty = np.zeros(len(keys), bool)
    return collect(scores, users, keys, r, p, task, empty, seed, c).astype(np.int32)


def scaling_checks(X, meta, order, seed, c, old):
    train, test = b.split(seed)
    ok = np.isfinite(X).all(axis=1)
    dev = by_task(X, meta, ok, train)
    out = {s: [] for s in SCALES}
    audit = []
    for p, t, gal, keys, draws in b.design(
        b.parts(meta, ok), order, seed, merged=False
    ):
        gix, _ = design_indices(gal)
        assert np.isin(meta[gix, 0], test).all()
        assert np.all(meta[gix, 1] != t) if p == "cross" else np.all(meta[gix, 2] == 0)
        assert not np.intersect1d(
            gix, np.concatenate([v for draw in draws for v in draw])
        ).size
        # No held-out task is available in a cross-task gallery. Use a single pooled
        # transform for both sides and compare with the matched development pool.
        devsrc = ok & np.isin(meta[:, 0], train)
        devsrc &= (meta[:, 1] != t) if p == "cross" else (meta[:, 1] == t)
        ix = np.flatnonzero(devsrc)
        if p == "cross":
            assert np.all(meta[ix, 1] != t)
        audit.append(
            {
                "run": c,
                "seed": seed,
                "protocol": p,
                "task": b.tasks[t],
                "gallery_fit_rows": len(gix),
                "development_source_rows": len(ix),
                "gallery_probe_overlap": 0,
                "development_eval_overlap": 0,
            }
        )
        variants = {"development": dev, "gallery": scale(X, gix)}
        if p == "cross":
            variants["development_source"] = scale(X, ix)
        for name, Z in variants.items():
            fit = fit_lda(Z, gal)
            assert np.array_equal(fit.classes_, list(gal))
            for r, sample in enumerate(draws):
                out[name].append(
                    cell_scores(
                        lda_scores(Z, fit, sample), fit.classes_, keys, r, p, t, seed, c
                    )
                )
    out = {k: np.concatenate(v) for k, v in out.items()}
    for name, arr in out.items():
        ref = old[old[:, 1] == 1] if name == "development_source" else old
        assert np.array_equal(arr[:, :7], ref[:, :7]), (
            name,
            c,
            seed,
            "legacy probe mismatch",
        )
    return out, audit


def raw_features(moves, targets, c):
    X = np.full((len(moves), 33), np.nan)
    for i, (m, tg) in enumerate(zip(moves, targets)):
        a = b.resample(*b.transform(m, c), 60)
        if len(a[0]) >= 5 and tg[2]:
            f = b.trial_features(*a, *tg)
            if f:
                X[i] = list(f.values())
    return X


def step2(legacy, cache, src, progress):
    meta, order, moves, targets = src
    for c in CORE:
        todo = [s for s in SEEDS if not (cache / f"scale-{c}-{s}.pkl").exists()]
        if not todo:
            continue
        print("Rebuilding unscaled features:", c, flush=True)
        X = raw_features(moves, targets, c)
        ok = np.isfinite(X).all(1)
        baseline = np.load(legacy / f"features-{c}.npy")
        assert np.array_equal(ok, np.isfinite(baseline).all(axis=1))
        assert np.allclose(
            by_task(X, meta, ok)[ok], baseline[ok], rtol=1e-10, atol=1e-10
        ), (c, "could not reproduce original features")
        for s in todo:
            print("LDA scaling", c, s, "/ 5", flush=True)
            old = b.load(legacy / f"lda-{c}-{s}.pkl")
            rec = scaling_checks(X, meta, order, s, c, old)
            b.store(cache / f"scale-{c}-{s}.pkl", rec)
            progress()


def eligible(legacy, cache, meta, moves):
    """A movement must be usable in every core condition by all four families."""
    common = np.ones(len(meta), bool)
    info = []
    for c in CORE:
        fn = cache / f"encoder-{c}.pkl"
        if not fn.exists():
            print("Encoding input windows:", c, flush=True)
            b.store(fn, deep.encoder_data(moves, c))
        x, length = b.load(fn)
        assert x.shape == (len(meta), 96, 6) and len(length) == len(meta)
        valid = np.isfinite(np.load(legacy / f"features-{c}.npy")).all(axis=1)
        this = valid & (length > 0)
        common &= this
        info.append(
            {
                "run": c,
                "source": len(meta),
                "lda_ccs_valid": int(valid.sum()),
                "neural_valid": int((length > 0).sum()),
                "eligible_here": int(this.sum()),
            }
        )
        del x, length
    for row in info:
        row.update(
            common_all_six=int(common.sum()), excluded=len(meta) - int(common.sum())
        )
    return common, info


def vector_set(model, diffs, ix):
    # Never drop short probes even if an entire batch has no complete block.
    if not any(sum(len(diffs[j]) for j in v) >= deep.EVENTS for v in ix):
        return [np.empty((0, 128), np.float32) for _ in ix]
    return deep.embedsets(model, ix, diffs)


def centroid(a):
    return deep.norm(a.mean(0)) if len(a) else np.zeros(128)


@torch.no_grad()
def neural_vectors(model, x, length, idx):
    out = np.zeros((len(length), 128), np.float32)
    for i in range(0, len(idx), 256):
        j = idx[i : i + 256]
        out[j] = (
            model(
                torch.from_numpy(x[j]).to(deep.device),
                torch.from_numpy(length[j]).to(deep.device),
            )
            .cpu()
            .numpy()
        )
    return out


def eval_models(legacy, c, s):
    ntrain = len(b.split(s)[0])
    nets = [deep.Fcn(ntrain), deep.Encoder()]
    for net, name in zip(nets, ["fcn", "neural"]):
        state = torch.load(
            legacy / f"{name}-{c}-{s}.pt", map_location="cpu", weights_only=True
        )
        net.load_state_dict(state, strict=True)
        net.to(deep.device).eval()
    return nets


def ccs_fit(gal, metrics, scaler, params, seed):
    rng = np.random.default_rng(seed)
    stack = [
        cl.blocks_of(np.concatenate(v), metrics, rng, cl.MAX_GALLERY_BLOCKS)
        for v in gal.values()
    ]
    labels = np.repeat(list(gal), list(map(len, stack)))
    model = cl.SVC(kernel="rbf", decision_function_shape="ovr", **params)
    model.fit(scaler.transform(np.vstack(stack)), labels)
    assert np.array_equal(model.classes_, list(gal))
    return model, rng


def ccs_scores(sample, metrics, rng, scaler, model):
    blocks = [cl.blocks_of(v, metrics, rng) for v in sample]
    sizes = list(map(len, blocks))
    assert min(sizes) > 0
    values = model.decision_function(scaler.transform(np.vstack(blocks)))
    return [v.mean(0) for v in np.split(values, np.cumsum(sizes)[:-1])]


def paired_windows(groups, order, seed):
    batches = []
    for merged in (False, True):
        batches.append(
            [
                cell
                for cell in b.design(groups, order, seed, merged=merged)
                if cell[0] == "cross"
            ]
        )
    for (p, t, gal, keys, draws), (_, t1, g1, k1, d1) in zip(*batches, strict=True):
        assert t == t1 and list(gal) == list(g1)
        assert np.array_equal(design_indices(gal)[0], design_indices(g1)[0])
        yield t, gal, [(SHARED[0], keys, draws), (SHARED[1], k1, d1)]


def hash_array(h, values):
    data = np.asarray(values, dtype="<i8").ravel()
    h.update(np.asarray([len(data)], dtype="<i8").tobytes())
    h.update(data.tobytes())


def aligned_scores(
    meta, order, valid, groups, seed, c, X, metrics, diffs, z, fcn, scaler, params
):
    out = {policy: {m: [] for m in sm.models} for policy in SHARED}
    _, test = b.split(seed)
    gallery_keys = [k for k in groups if k[0] in test]
    reps = dict(
        zip(gallery_keys, vector_set(fcn, diffs, [groups[k] for k in gallery_keys]))
    )
    cells = []
    plan_digest = hashlib.sha256()
    for t, gal, policies in paired_windows(groups, order, seed):
        users = list(gal)
        assert set(users).issubset(test)
        gallery, labels = design_indices(gal)
        assert (meta[gallery, 1] != t).all() and np.array_equal(
            meta[gallery, 0], labels
        )
        assert valid[gallery].all()
        hash_array(plan_digest, gallery)
        hash_array(plan_digest, users)
        lda = fit_lda(X, gal)
        assert np.array_equal(lda.classes_, users)
        svm, rng0 = ccs_fit(gal, metrics, scaler, params, seed)
        ng = deep.norm(np.stack([z[np.concatenate(v)].mean(0) for v in gal.values()]))
        fg = []
        for u in users:
            chunks = [
                reps[u, j, k]
                for j in sorted(range(4), key=b.tasks.__getitem__)
                if j != t
                for k in (0, 1)
                if (u, j, k) in reps
            ]
            fg.append(centroid(np.concatenate(chunks)))
        fg = np.stack(fg)
        for mode, keys, draws in policies:
            rng = copy.deepcopy(rng0)
            for r, sample in enumerate(draws):
                assert len(keys) == len(sample)
                ids = np.concatenate(sample)
                sizes = np.array(list(map(len, sample)))
                assert valid[ids].all() and np.all(meta[ids, 1] == t)
                assert np.array_equal(
                    meta[ids, 0], np.repeat([k[0] for k in keys], sizes)
                )
                assert np.all((5 <= sizes) & (sizes <= 25))
                if mode == SHARED[0]:
                    assert np.array_equal(
                        meta[ids, 2], np.repeat([k[1] for k in keys], sizes)
                    )
                for v in sample:
                    assert len(np.unique(v)) == len(v)
                hash_array(plan_digest, keys)
                hash_array(plan_digest, sizes)
                hash_array(plan_digest, ids)
                # Each scorer receives exactly this ordered list of trial indices.
                fp = vector_set(fcn, diffs, sample)
                empty = np.array([not len(v) for v in fp])
                scores = {
                    "lda": lda_scores(X, lda, sample),
                    "ccs": ccs_scores(sample, metrics, rng, scaler, svm),
                    "neural": [ng @ deep.norm(z[v].mean(0)) for v in sample],
                    "fcn": [
                        fg @ centroid(v) if len(v) else np.zeros(len(users)) for v in fp
                    ],
                }
                for m, v in scores.items():
                    out[mode][m].append(
                        cell_scores(
                            v,
                            users,
                            keys,
                            r,
                            "cross",
                            t,
                            seed,
                            c,
                            empty if m == "fcn" else None,
                        )
                    )
                cells.append(
                    {
                        "run": c,
                        "policy": mode,
                        "seed": seed,
                        "task": b.tasks[t],
                        "repeat": r,
                        "candidates": len(users),
                        "enrollment_movements": len(gallery),
                        "probes": len(keys),
                        "authors": len({k[0] for k in keys}),
                        "movements": len(ids),
                        "min_k": int(sizes.min()),
                        "max_k": int(sizes.max()),
                        "ccs_tail_movements": int((sizes % 5).sum()),
                        "fcn_empty": int(empty.sum()),
                    }
                )
    for mode, models in out.items():
        for m, a in models.items():
            models[m] = np.concatenate(a)
        assert all(
            np.array_equal(a[:, :6], models["lda"][:, :6]) for a in models.values()
        )
    return out, cells, plan_digest.hexdigest()


def step3(legacy, cache, src, progress):
    meta, order, moves, _ = src
    valid, coverage = eligible(legacy, cache, meta, moves)
    b.store(cache / "coverage.pkl", coverage)
    groups = b.parts(meta, valid)
    for c in CORE:
        todo = [s for s in SEEDS if not (cache / f"matched-{c}-{s}.pkl").exists()]
        if not todo:
            continue
        x, length = b.load(cache / f"encoder-{c}.pkl")
        X = np.load(legacy / f"features-{c}.npy")
        print("Preparing matched evaluation:", c, flush=True)
        diffs, _ = b.fcn_data(c, moves)
        metrics = [cl.angle_metrics(*b.transform(m, c)) for m in moves]
        for s in todo:
            print("Matched protocols", c, s, "/ 5", flush=True)
            torch.manual_seed(s)
            fcn, encoder = eval_models(legacy, c, s)
            idx = np.flatnonzero(valid & np.isin(meta[:, 0], b.split(s)[1]))
            z = neural_vectors(encoder, x, length, idx)
            scaler, params = cl.prep_ccs(s, metrics, meta)
            data = aligned_scores(
                meta,
                order,
                valid,
                groups,
                s,
                c,
                X,
                metrics,
                diffs,
                z,
                fcn,
                scaler,
                params,
            )
            b.store(cache / f"matched-{c}-{s}.pkl", data)
            progress()
            del fcn, encoder, z
        del x, length, X, diffs, metrics
