from __future__ import annotations
from score import *
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

BLOCK = 5
MAX_GALLERY_BLOCKS = 60
DIR_EDGES = np.linspace(-np.pi, np.pi, 9)
ANG_EDGES = np.linspace(0, np.pi, 9)
CD_EDGES = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3, 4, np.inf])


def angle_metrics(
    t: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, ...]:
    pts = np.stack([x, y], axis=1)
    keep = np.concatenate([[True], np.any(np.diff(pts, axis=0) != 0, axis=1)])
    pts, tt = pts[keep], t[keep]
    if len(pts) < 3:
        return np.empty(0), np.empty(0), np.empty(0), np.nan
    ab = np.diff(pts, axis=0)
    direction = np.arctan2(ab[:, 1], ab[:, 0])
    a, b, c = pts[:-2], pts[1:-1], pts[2:]
    ba, bc = a - b, c - b
    cos = np.sum(ba * bc, axis=1) / (
        np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1)
    )
    curvature_angle = np.arccos(np.clip(cos, -1, 1))
    ac = c - a
    ac_len = np.linalg.norm(ac, axis=1)
    cross = np.abs(ac[:, 0] * (b - a)[:, 1] - ac[:, 1] * (b - a)[:, 0])
    perp = np.where(ac_len > 0, cross / np.maximum(ac_len, 1e-9), 0)
    curvature_distance = np.log10(np.clip(ac_len / np.maximum(perp, 1e-3), 1, 1e6))
    path = np.sum(np.linalg.norm(ab, axis=1))
    speed = path / max(tt[-1] - tt[0], 1.0)
    return direction, curvature_angle, curvature_distance, speed


def ccs_block_features(metrics: list) -> np.ndarray:
    d = np.concatenate([m[0] for m in metrics])
    a = np.concatenate([m[1] for m in metrics])
    c = np.concatenate([m[2] for m in metrics])
    s = np.log(
        np.array([m[3] for m in metrics if np.isfinite(m[3]) and m[3] > 0]) + 1e-6
    )
    pdf = lambda v, e: np.histogram(v, bins=e)[0] / max(len(v), 1)  # noqa: E731
    return np.concatenate(
        [
            pdf(d, DIR_EDGES),
            pdf(a, ANG_EDGES),
            pdf(c, CD_EDGES),
            [s.mean() if len(s) else 0.0, s.std() if len(s) else 0.0],
        ]
    )


def blocks_of(
    indices: np.ndarray,
    metrics: list,
    rng: np.random.Generator,
    limit: int | None = None,
) -> np.ndarray:
    order = rng.permutation(indices)
    chunks = [order[i : i + BLOCK] for i in range(0, len(order) - BLOCK + 1, BLOCK)]
    if limit and len(chunks) > limit:
        chunks = [chunks[i] for i in rng.choice(len(chunks), limit, replace=False)]
    return (
        np.array([ccs_block_features([metrics[j] for j in c]) for c in chunks])
        if chunks
        else np.empty((0, 26))
    )


def tune_svm(
    background: np.ndarray, owners: np.ndarray, rng: np.random.Generator
) -> dict:
    """Pick C and gamma by self-vs-others AUC on training users only."""
    grid = [{"C": c, "gamma": g} for c in (1, 10, 100) for g in ("scale", 0.05, 0.5)]
    users = rng.choice(
        np.unique(owners), size=min(25, len(np.unique(owners))), replace=False
    )
    best, best_auc = grid[0], -1.0
    for params in grid:
        aucs = []
        for u in users:
            pos = background[owners == u]
            neg = background[owners != u]
            neg = neg[rng.choice(len(neg), size=len(pos), replace=False)]
            X, y = np.vstack([pos, neg]), np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            folds = StratifiedKFold(3, shuffle=True, random_state=0)
            for train, test in folds.split(X, y):
                model = SVC(kernel="rbf", **params).fit(X[train], y[train])
                aucs.append(roc_auc_score(y[test], model.decision_function(X[test])))
        if np.mean(aucs) > best_auc:
            best, best_auc = params, float(np.mean(aucs))
    print(f"  CCS2011 SVM params {best} (training-user AUC {best_auc:.3f})", flush=True)
    return best


def assemble(c, meta, moves, targets, ccs):
    path = private / f"features-{c}.npy"
    X = np.full((len(meta), 33), np.nan) if not path.exists() else np.load(path)
    calculate = not path.exists()
    metrics = []
    for i, (m, tg) in enumerate(zip(moves, targets)):
        v = transform(m, c)
        if calculate:
            g = resample(*v, 60)
            if len(g[0]) >= 5 and tg[2]:
                f = trial_features(*g, *tg)
                if f:
                    X[i] = list(f.values())
        if ccs:
            metrics.append(angle_metrics(*v))
    ok = np.isfinite(X).all(1)
    if calculate:
        for t in range(4):
            ix = (meta[:, 1] == t) & ok
            A = X[ix]
            sd = A.std(0, ddof=1)
            sd[sd == 0] = 1
            X[ix] = np.clip((A - A.mean(0)) / sd, -6, 6)
        with path.with_suffix(".partial").open("wb") as tmp:
            np.save(tmp, X)
        path.with_suffix(".partial").replace(path)
    print(c, ok.sum(), time.ctime(), flush=True)
    return X, ok, metrics


def prep_ccs(seed, metrics, meta):
    rng = np.random.default_rng(seed)
    bg = []
    owners = []
    for u in split(seed)[0]:
        b = blocks_of(np.flatnonzero(meta[:, 0] == u), metrics, rng, 40)
        bg.append(b)
        owners.extend([u] * len(b))
    bg = np.vstack(bg)
    scaler = StandardScaler().fit(bg)
    params = tune_svm(scaler.transform(bg), np.array(owners), rng)
    return scaler, params


def classical(model, c, seed, meta, order, X, groups, metrics):
    if model == "ccs":
        scaler, params = prep_ccs(seed, metrics, meta)
    rows = []
    for proto, t, gal, keys, draws in design(groups, order, seed, merged=False):
        if model == "lda":
            stack = [np.concatenate(v) for v in gal.values()]
            labels = np.repeat(list(gal), list(map(len, stack)))
            fitted = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(
                X[np.concatenate(stack)], labels
            )
        else:
            rg = np.random.default_rng(seed)
            stack = [
                blocks_of(np.concatenate(v), metrics, rg, MAX_GALLERY_BLOCKS)
                for v in gal.values()
            ]
            labels = np.repeat(list(gal), list(map(len, stack)))
            fitted = SVC(kernel="rbf", decision_function_shape="ovr", **params).fit(
                scaler.transform(np.vstack(stack)), labels
            )
        for r, draw in enumerate(draws):
            if model == "lda":
                values = fitted.predict_log_proba(X[np.concatenate(draw)])
                sizes = list(map(len, draw))
            else:
                parts_draw = [blocks_of(p, metrics, rg) for p in draw]
                sizes = list(map(len, parts_draw))
                values = fitted.decision_function(
                    scaler.transform(np.vstack(parts_draw))
                )
            scores = [s.mean(0) for s in np.split(values, np.cumsum(sizes)[:-1])]
            rows.append(
                collect(
                    scores,
                    fitted.classes_,
                    keys,
                    r,
                    proto,
                    t,
                    np.array(sizes) == 0,
                    seed,
                    c,
                )
            )
    save_result(model, c, seed, rows)


if __name__ == "__main__":
    meta, order, moves, targets = load(private / "source.pkl")
    model = sys.argv[1]
    with threadpool_limits(limits=1):
        for c in sys.argv[2:] or [
            "raw",
            "down4",
            "k2",
            "uniform",
            "down1",
            "original",
            "count",
            "long_gaps",
        ]:
            seeds = [
                i
                for i in range(1, int(os.environ.get("LAST_SEED", 5)) + 1)
                if not (private / f"{model}-{c}-{i}.pkl").exists()
            ]
            if not seeds:
                continue
            if model == "ccs":
                if not (private / f"features-{c}.npy").exists():
                    raise RuntimeError("Run lda before ccs for this condition")
            X, ok, metrics = assemble(c, meta, moves, targets, model == "ccs")
            groups = parts(meta, ok)
            for seed in seeds:
                classical(model, c, seed, meta, order, X, groups, metrics)
            del metrics
