"""Re-implementations of two published mouse-dynamics attackers under our linkage protocol.

Every attacker gets the same user split, the same enrolment (gallery) and probe movements, and
the same probe budget (k = 25 movements); only the representation and the scoring differ.

ccs2011_svm   Zheng, Paloski & Wang, CCS 2011 ("An Efficient User Verification System via Mouse
              Movements"). Per raw recorded point: direction (angle of AB to the horizontal),
              angle of curvature (angle ABC) and curvature distance (|AC| / distance of B to AC);
              per movement: speed (path length / duration). A block of BLOCK movements becomes
              the PDFs of the three angle-based metrics (8 bins each) plus mean and SD of log
              speed. One RBF-SVM per enrolled user, self blocks vs. an equal number of blocks
              drawn from a background population (the training users, as the paper's forum
              users), repeated VOTES times with fresh background draws (the paper's majority
              vote; we average decision values instead of voting so users can be ranked).
              C and gamma are chosen once by cross-validation on training users only.
              Not specified in the paper and chosen here: bin edges, block size, the omission of
              pause-and-click (not available for free-form segments).

sapimouse_fcn Antal, Fejer & Buza, SACI 2021 ("SapiMouse"), official code
              github.com/margitantal68/sapimouse: blocks of 128 raw events of |dx|, |dy|, z-scored
              per block; FCN Conv1D(128, k8) - Conv1D(256, k5) - Conv1D(128, k3), each with batch
              norm and ReLU, global average pooling, softmax over training users; Adam. The
              128-D pooled output is the feature. We train it on the training users, then link
              held-out users by cosine similarity to enrolment centroids (as for our encoder).
              Raw event-driven input, as in the original: it can use the device's event rate.

ccs2011_mcsvm Identification adaptation of the same CCS 2011 features: one multi-class RBF-SVM
              over the enrolled users (the per-user SVMs above were built for 1:1 verification
              and their decision values are not calibrated across users).

Usage: uv run python -I scripts/prior_attackers.py --seed N [--datasets ...] [--attackers ...] [--tag T]
"""

import argparse
import datetime as dt
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from torch import nn  # noqa: E402
from tqdm import tqdm  # noqa: E402

from free_features import SOURCES, load, segments  # noqa: E402
from metric_attack import TRAIN_FRACTION, link, protocols, split_users, summarize  # noqa: E402
from privacy_utility import windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase1"
K = 25
REPEATS = 3
BLOCK = 5            # movements per CCS 2011 block
VOTES = 5            # SVMs per user with fresh background draws
EVENTS = 128         # SapiMouse block length (raw events)
MAX_GALLERY_BLOCKS = 60
MIN_GALLERY, MIN_PROBE = 5, 10
SEED_SEGMENTS = 20261009


# ---------------------------------------------------------------- data

def free_raw(name: str) -> tuple[list, pd.DataFrame]:
    """Raw movement segments of a free-form dataset, same segmentation and sampling as
    free_features.py / sequences.py (cached)."""
    path = ROOT / "cache" / name / "raw_segments_all.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)  # noqa: S301 -- produced by this script
    root, pattern, name_re = SOURCES[name]
    rng = np.random.default_rng(SEED_SEGMENTS)
    moves, meta = [], []
    for file in tqdm(sorted(root.glob(f"*/{pattern}")), desc=name):
        match = name_re.fullmatch(file.name)
        if match is None:
            continue
        try:
            segs = segments(load(file))
        except pl.exceptions.PolarsError:
            continue
        if len(segs) > 400:
            segs = [segs[i] for i in np.sort(rng.choice(len(segs), 400, replace=False))]
        date = dt.date(int(match[1]), int(match[2]), int(match[3]))
        for index, (t, x, y, kind, _hold) in enumerate(segs):
            moves.append((t, x, y))
            meta.append({"user": file.parent.name, "session": f"{file.parent.name}/{file.stem}",
                         "session_date": date, "segment": index, "kind": kind,
                         "session_kind": match[4] if name == "sapimouse" else ""})
    frame = pd.DataFrame(meta)
    with path.open("wb") as f:
        pickle.dump((moves, frame), f)
    return moves, frame


def load_raw(name: str) -> tuple[list, pd.DataFrame]:
    moves, meta = windows() if name == "findlater" else free_raw(name)
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    return moves, meta


# ---------------------------------------------------------------- CCS 2011

DIR_EDGES = np.linspace(-np.pi, np.pi, 9)
ANG_EDGES = np.linspace(0, np.pi, 9)
CD_EDGES = np.array([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, np.inf])  # log10 curvature distance


def angle_metrics(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    pts = np.stack([x, y], axis=1)
    keep = np.concatenate([[True], np.any(np.diff(pts, axis=0) != 0, axis=1)])
    pts, tt = pts[keep], t[keep]
    if len(pts) < 3:
        return np.empty(0), np.empty(0), np.empty(0), np.nan
    ab = np.diff(pts, axis=0)
    direction = np.arctan2(ab[:, 1], ab[:, 0])
    a, b, c = pts[:-2], pts[1:-1], pts[2:]
    ba, bc = a - b, c - b
    cos = np.sum(ba * bc, axis=1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1))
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
    s = np.log(np.array([m[3] for m in metrics if np.isfinite(m[3]) and m[3] > 0]) + 1e-6)
    pdf = lambda v, e: np.histogram(v, bins=e)[0] / max(len(v), 1)  # noqa: E731
    return np.concatenate([pdf(d, DIR_EDGES), pdf(a, ANG_EDGES), pdf(c, CD_EDGES),
                           [s.mean() if len(s) else 0.0, s.std() if len(s) else 0.0]])


def blocks_of(indices: np.ndarray, metrics: list, rng: np.random.Generator,
              limit: int | None = None) -> np.ndarray:
    order = rng.permutation(indices)
    chunks = [order[i:i + BLOCK] for i in range(0, len(order) - BLOCK + 1, BLOCK)]
    if limit and len(chunks) > limit:
        chunks = [chunks[i] for i in rng.choice(len(chunks), limit, replace=False)]
    return np.array([ccs_block_features([metrics[j] for j in c]) for c in chunks]) if chunks else np.empty((0, 26))


def tune_svm(background: np.ndarray, owners: np.ndarray, rng: np.random.Generator) -> dict:
    """Pick C and gamma by self-vs-others AUC on training users only."""
    grid = [{"C": c, "gamma": g} for c in (1, 10, 100) for g in ("scale", 0.05, 0.5)]
    users = rng.choice(np.unique(owners), size=min(25, len(np.unique(owners))), replace=False)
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


class CcsScorer:
    def __init__(self, metrics: list, gallery: pd.DataFrame, background: np.ndarray,
                 params: dict, scaler: StandardScaler, rng: np.random.Generator) -> None:
        self.metrics, self.scaler = metrics, scaler
        self.users = sorted(gallery.user.unique())
        self.models = []
        for u in self.users:
            own = blocks_of(gallery.index[gallery.user == u].to_numpy(), metrics, rng, MAX_GALLERY_BLOCKS)
            own = scaler.transform(own)
            votes = []
            for _ in range(VOTES):
                neg = background[rng.choice(len(background), size=len(own), replace=False)]
                X, y = np.vstack([own, neg]), np.r_[np.ones(len(own)), np.zeros(len(neg))]
                votes.append(SVC(kernel="rbf", **params).fit(X, y))
            self.models.append(votes)
        self.rng = rng

    def __call__(self, rows: pd.DataFrame) -> np.ndarray:
        probe = self.scaler.transform(blocks_of(rows.index.to_numpy(), self.metrics, self.rng))
        if len(probe) == 0:
            return np.zeros(len(self.users))
        return np.array([np.mean([m.decision_function(probe).mean() for m in votes])
                         for votes in self.models])


class CcsMulticlassScorer:
    """Identification adaptation of CCS 2011: one multi-class RBF-SVM over all enrolled users'
    gallery blocks (same features and C/gamma); probe score = mean one-vs-rest decision value."""

    def __init__(self, metrics: list, gallery: pd.DataFrame, params: dict, scaler: StandardScaler,
                 rng: np.random.Generator) -> None:
        self.metrics, self.scaler, self.rng = metrics, scaler, rng
        X, y = [], []
        for u in sorted(gallery.user.unique()):
            b = blocks_of(gallery.index[gallery.user == u].to_numpy(), metrics, rng, MAX_GALLERY_BLOCKS)
            X.append(b)
            y += [u] * len(b)
        self.model = SVC(kernel="rbf", decision_function_shape="ovr", **params).fit(
            scaler.transform(np.vstack(X)), np.array(y))
        self.users = list(self.model.classes_)

    def __call__(self, rows: pd.DataFrame) -> np.ndarray:
        probe = self.scaler.transform(blocks_of(rows.index.to_numpy(), self.metrics, self.rng))
        if len(probe) == 0:
            return np.zeros(len(self.users))
        return self.model.decision_function(probe).mean(axis=0)


# ---------------------------------------------------------------- SapiMouse FCN

class Fcn(nn.Module):
    """Official SapiMouse FCN (util/fcn.py), re-written in PyTorch."""

    def __init__(self, classes: int, filters: int = 128) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(2, filters, 8, padding="same"), nn.BatchNorm1d(filters), nn.ReLU(),
            nn.Conv1d(filters, 2 * filters, 5, padding="same"), nn.BatchNorm1d(2 * filters), nn.ReLU(),
            nn.Conv1d(2 * filters, filters, 3, padding="same"), nn.BatchNorm1d(filters), nn.ReLU())
        self.head = nn.Linear(filters, classes)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x).mean(dim=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def diffs(moves: list) -> list[np.ndarray]:
    return [np.abs(np.diff(np.stack([x, y], axis=1), axis=0)) for _t, x, y in moves]


def event_blocks(parts: list[np.ndarray]) -> np.ndarray:
    """Concatenate |dx|,|dy| streams and cut into z-scored blocks of EVENTS (shape n, 2, EVENTS)."""
    if not parts:
        return np.empty((0, 2, EVENTS), dtype=np.float32)
    stream = np.concatenate(parts)
    n = len(stream) // EVENTS
    if n == 0:
        return np.empty((0, 2, EVENTS), dtype=np.float32)
    blocks = stream[: n * EVENTS].reshape(n, EVENTS, 2).transpose(0, 2, 1).astype(np.float32)
    flat = blocks.reshape(n, -1)
    sd = flat.std(axis=1, keepdims=True)
    sd[sd == 0] = 1e-4
    return ((flat - flat.mean(axis=1, keepdims=True)) / sd).reshape(n, 2, EVENTS)


def train_fcn(d: list[np.ndarray], meta: pd.DataFrame, train_users: set[str], device: str,
              seed: int, epochs: int = 30) -> Fcn:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    users = sorted(train_users)
    for label, u in enumerate(users):
        for _session, part in meta[meta.user == u].groupby("session"):
            b = event_blocks([d[i] for i in part.index])
            xs.append(b)
            ys.append(np.full(len(b), label))
    X, y = np.concatenate(xs), np.concatenate(ys)
    order = rng.permutation(len(y))
    split = int(0.8 * len(y))
    tr, va = order[:split], order[split:]
    model = Fcn(len(users)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-4)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y).long()
    best, best_state = np.inf, None
    for epoch in range(epochs):
        model.train()
        for i in range(0, len(tr), 64):
            idx = torch.from_numpy(tr[i:i + 64])
            loss = nn.functional.cross_entropy(model(Xt[idx].to(device)), yt[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([nn.functional.cross_entropy(model(Xt[torch.from_numpy(va[i:i + 1024])].to(device)),
                                                      yt[torch.from_numpy(va[i:i + 1024])].to(device)).item()
                          for i in range(0, len(va), 1024)])
        sched.step(vl)
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 9:
            print(f"  FCN epoch {epoch + 1}: val loss {vl:.3f}", flush=True)
    model.load_state_dict(best_state)
    print(f"  FCN trained on {len(users)} users, {len(y)} blocks; best val loss {best:.3f}", flush=True)
    return model.eval()


class FcnScorer:
    def __init__(self, model: Fcn, d: list[np.ndarray], gallery: pd.DataFrame, device: str) -> None:
        self.model, self.d, self.device = model, d, device
        self.users = sorted(gallery.user.unique())
        cents = []
        for u in self.users:
            feats = [self.embed(part.index) for _s, part in gallery[gallery.user == u].groupby("session")]
            feats = np.concatenate([f for f in feats if len(f)]) if any(len(f) for f in feats) else np.zeros((1, 128))
            c = feats.mean(axis=0)
            cents.append(c / max(np.linalg.norm(c), 1e-9))
        self.centroids = np.stack(cents)

    @torch.no_grad()
    def embed(self, index) -> np.ndarray:
        b = event_blocks([self.d[i] for i in index])
        if len(b) == 0:
            return np.empty((0, 128))
        z = self.model.features(torch.from_numpy(b).to(self.device)).cpu().numpy()
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-9)

    def __call__(self, rows: pd.DataFrame) -> np.ndarray:
        z = self.embed(rows.index)
        if len(z) == 0:
            return np.zeros(len(self.users))
        p = z.mean(axis=0)
        return self.centroids @ (p / max(np.linalg.norm(p), 1e-9))


# ---------------------------------------------------------------- evaluation

def evaluate(name: str, moves: list, meta: pd.DataFrame, eval_users: set[str], scorers: dict,
             seed: int) -> list[dict]:
    sub = meta[meta.user.isin(eval_users)]
    records = []
    for protocol, group, gallery_mask, probe_mask in protocols(name, sub):
        gallery = sub[gallery_mask.loc[sub.index]]
        counts = gallery.user.value_counts()
        enrolled = set(counts[counts >= MIN_GALLERY].index)
        gallery = gallery[gallery.user.isin(enrolled)]
        probes = sub[probe_mask.loc[sub.index] & sub.user.isin(enrolled)]
        probes = probes.groupby("session").filter(lambda p: len(p) >= (5 if name == "findlater" else MIN_PROBE))
        if probes.empty:
            continue
        for attacker, make in scorers.items():
            started = time.time()
            scorer = make(gallery)
            rng = np.random.default_rng(seed)
            for repeat in range(REPEATS):
                result = link(scorer, scorer.users, probes[probes.user.isin(set(scorer.users))], K, rng)
                records.append(summarize(result, dataset=name, protocol=protocol, group=group,
                                         attacker=attacker, k=K, repeat=repeat,
                                         enrolled=len(scorer.users), chance=1 / len(scorer.users)))
            print(f"  {name} {protocol}:{group} {attacker} top1={np.mean([r['top1'] for r in records[-REPEATS:]]):.3f}"
                  f" ({time.time() - started:.0f}s)", flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--datasets", nargs="+", default=["findlater", "sapimouse", "dfl"])
    parser.add_argument("--attackers", nargs="+",
                        default=["ccs2011_svm", "ccs2011_mcsvm", "sapimouse_fcn"])
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    f_moves, f_meta = load_raw("findlater")
    train_users = split_users(f_meta.user.unique(), TRAIN_FRACTION, args.seed)
    # Training-user material shared by both attackers (attackers learn only from Findlater).
    f_metrics = [angle_metrics(t, x, y) for t, x, y in tqdm(f_moves, desc="angle metrics")]
    background, owners = [], []
    for u in sorted(train_users):
        b = blocks_of(f_meta.index[f_meta.user == u].to_numpy(), f_metrics, rng, 40)
        background.append(b)
        owners += [u] * len(b)
    background, owners = np.vstack(background), np.array(owners)
    scaler = StandardScaler().fit(background)
    background = scaler.transform(background)
    params = tune_svm(background, owners, rng)
    f_diffs = diffs(f_moves)
    fcn = train_fcn(f_diffs, f_meta, train_users, device, args.seed) if "sapimouse_fcn" in args.attackers else None
    records = []
    for name in args.datasets:
        moves, meta = (f_moves, f_meta) if name == "findlater" else load_raw(name)
        metrics = f_metrics if name == "findlater" else [angle_metrics(t, x, y) for t, x, y in moves]
        d = f_diffs if name == "findlater" else diffs(moves)
        own_train = split_users(meta.user.unique(), TRAIN_FRACTION if name != "dfl" else 0.0, args.seed)
        eval_users = set(meta.user.unique()) - own_train
        scorers = {
            "ccs2011_svm": lambda g, m=metrics: CcsScorer(m, g, background, params, scaler,
                                                          np.random.default_rng(args.seed)),
            "ccs2011_mcsvm": lambda g, m=metrics: CcsMulticlassScorer(m, g, params, scaler,
                                                                      np.random.default_rng(args.seed)),
            "sapimouse_fcn": lambda g, d=d: FcnScorer(fcn, d, g, device),
        }
        scorers = {k: v for k, v in scorers.items() if k in args.attackers}
        print(f"evaluating {name}: {len(eval_users)} held-out users", flush=True)
        records += evaluate(name, moves, meta, eval_users, scorers, args.seed)
        OUT.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).assign(seed=args.seed).to_csv(OUT / f"prior_attackers_split{args.seed}{args.tag}.csv", index=False)


if __name__ == "__main__":
    main()
