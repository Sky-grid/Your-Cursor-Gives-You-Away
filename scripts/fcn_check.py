"""Check our PyTorch port of the SapiMouse FCN against the official protocol (github.com/margitantal68/sapimouse).

Official protocol (main_mouse_blocks.py, util/oneclass.py, read from the repository copy in external/sapimouse_official):
  - FCN trained on users 1-72 (3-min and 1-min sessions pooled); features = global-average-pooling output (128-D).
  - Users 73-120: per user, OneClassSVM(gamma='scale') on the 3-min blocks; score_samples on the user's 1-min blocks
    (positives) and on all other evaluated users' 1-min blocks (negatives); scores of k = 1..5 consecutive blocks are
    averaged (sliding window, in place, as in the original); per-user AUC and EER, mean and SD over users.
  - "Global" AUC/EER: pooled scores after the original score normalization. The original draws unseeded uniform values
    for clipped scores; here they come from a seeded generator. The repository's results/roc_k.csv (its shipped model)
    gives global AUC 0.876 / 0.918 / 0.940 / 0.942 / 0.950 for k = 1..5.
  Replicated quirks: pd.read_csv without header=None (the first block of each file becomes the header), per-block z-score
  over all 256 values, X.reshape(-1, 128, 2) (the CSV holds 128 |dx| then 128 |dy|, so this pairs adjacent time steps).

Variants (one training run each, seed 1):
  a   official blocks, official reshape, our training (prior_attackers.train_fcn settings: Adam 1e-3, batch 64,
      30 epochs, plateau patience 5, 80/20 split)
  a2  official blocks, channels = |dx| and |dy| (the layout of our port), our training
  b   official blocks, official reshape, official training (Adam 1e-3, batch 16, 100 epochs, plateau patience 50,
      min lr 1e-4, 20% validation split with random_state 11235; best validation loss kept)
  c   our extraction (prior_attackers.free_raw segments -> diffs -> event_blocks) and prior_attackers.train_fcn: the
      attacker as used in the paper

Output: results/fcn_check/fcn_check.csv (+ repository reference rows from roc_k.csv), logs on screen.
Usage: uv run python -I -W ignore scripts/fcn_check.py [--variants a a2 b c] [--seed 1]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn import metrics  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.svm import OneClassSVM  # noqa: E402
from torch import nn  # noqa: E402

from prior_attackers import EVENTS, Fcn, diffs, event_blocks, free_raw, train_fcn  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "external" / "sapimouse_official" / "extracted" / "sapimouse-main"
OUT = ROOT / "results" / "fcn_check"
TRAIN_USERS, EVAL_USERS = range(1, 73), range(73, 121)
BLOCKS = range(1, 6)


# ---------------------------------------------------------------- data
def official_blocks(session: str, layout: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(REPO / "input_csv_mouse" / f"sapimouse_ABS_dx_dy_{session}.csv")  # header quirk kept
    X, y = df.to_numpy(dtype=np.float64)[:, :-1], df.to_numpy()[:, -1].astype(int)
    sd = X.std(axis=1, keepdims=True)
    sd[sd == 0] = 1e-4
    X = (X - X.mean(axis=1, keepdims=True)) / sd  # normalize_rows(ZSCORE)
    if layout == "official":
        X = X.reshape(-1, EVENTS, 2).transpose(0, 2, 1)  # Keras (steps, channels) -> torch (channels, steps)
    else:
        X = X.reshape(-1, 2, EVENTS)  # channel 0 = 128 |dx|, channel 1 = 128 |dy|
    return X.astype(np.float32), y


def our_blocks() -> tuple[dict, list, pd.DataFrame]:
    moves, meta = free_raw("sapimouse")
    d = diffs(moves)
    meta = meta.reset_index(drop=True).assign(uid=meta.user.str.replace("user", "").astype(int))
    by = {}
    for kind in ("3min", "1min"):
        xs, ys = [], []
        for uid in sorted(meta.uid.unique()):
            for _s, part in meta[(meta.uid == uid) & (meta.session_kind == kind)].groupby("session"):
                b = event_blocks([d[i] for i in part.index])
                xs.append(b)
                ys.append(np.full(len(b), uid))
        by[kind] = (np.concatenate(xs), np.concatenate(ys))
    return by, d, meta


# ---------------------------------------------------------------- training
def fit(X: np.ndarray, y: np.ndarray, device: str, seed: int, setting: str) -> Fcn:
    torch.manual_seed(seed)
    classes = np.unique(y)
    labels = np.searchsorted(classes, y)
    if setting == "ours":  # mirrors prior_attackers.train_fcn
        epochs, batch, patience = 30, 64, 5
        order = np.random.default_rng(seed).permutation(len(y))
        tr, va = order[: int(0.8 * len(y))], order[int(0.8 * len(y)):]
    else:  # official util/model.py + util/fcn.py
        epochs, batch, patience = 100, int(min(0.8 * len(y) / 10, 16)), 50
        tr, va = train_test_split(np.arange(len(y)), test_size=0.2, random_state=11235)
    model = Fcn(len(classes)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=patience, min_lr=1e-4)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(labels).long()
    rng = np.random.default_rng(seed)
    best, best_state = np.inf, None
    for epoch in range(epochs):
        model.train()
        idx_all = tr if setting == "ours" else rng.permutation(tr)
        for i in range(0, len(idx_all), batch):
            idx = torch.from_numpy(idx_all[i:i + batch])
            if len(idx) < 2:
                continue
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
            print(f"  epoch {epoch + 1}: val loss {vl:.3f}", flush=True)
    model.load_state_dict(best_state)
    print(f"  trained on {len(classes)} users, {len(y)} blocks ({setting}); best val loss {best:.3f}", flush=True)
    return model.eval()


@torch.no_grad()
def features(model: Fcn, X: np.ndarray, device: str) -> np.ndarray:
    return np.concatenate([model.features(torch.from_numpy(X[i:i + 2048]).to(device)).cpu().numpy()
                           for i in range(0, len(X), 2048)])


# ---------------------------------------------------------------- official evaluation
def auc_eer(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    y = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    fpr, tpr, _ = metrics.roc_curve(y, np.concatenate([neg, pos]), pos_label=1)
    fnr = 1 - tpr
    i = np.argmin(np.abs(fnr - fpr))
    return metrics.auc(fpr, tpr), 0.5 * (fpr[i] + fnr[i])


def aggregate(scores: np.ndarray, k: int) -> np.ndarray:
    for i in range(len(scores) - k + 1):  # in place, as in oneclass.py
        scores[i] = np.average(scores[i:i + k])
    return scores


def normalize(pos: np.ndarray, neg: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    pair = np.array([pos[0], neg[0]])  # oneclass.score_normalization uses column 0 of DataFrame([pos, neg])
    lo, hi = pair.mean() - 2 * pair.std(ddof=1), pair.mean() + 2 * pair.std(ddof=1)
    out = []
    for s in (pos, neg):
        s = (s - lo) / (hi - lo)
        s = np.where(s < 0, rng.uniform(0.0, 0.05, len(s)), s)
        s = np.where(s > 1, rng.uniform(0.95, 1.0, len(s)), s)
        out.append(s)
    return out[0], out[1]


def evaluate(enrol: tuple, test: tuple, k: int, seed: int) -> dict:
    (fe, ue), (ft, ut) = enrol, test
    rng = np.random.default_rng(seed)
    aucs, eers, gpos, gneg = [], [], [], []
    for u in np.unique(ue):
        clf = OneClassSVM(gamma="scale").fit(fe[ue == u])
        pos = aggregate(clf.score_samples(ft[ut == u]), k)
        neg = aggregate(clf.score_samples(ft[ut != u]), k)
        a, e = auc_eer(pos, neg)
        aucs.append(a)
        eers.append(e)
        p, n = normalize(pos, neg, rng)
        gpos.append(p)
        gneg.append(n)
    ga, ge = auc_eer(np.concatenate(gpos), np.concatenate(gneg))
    return {"blocks": k, "users": len(aucs), "auc_user_mean": np.mean(aucs), "auc_user_sd": np.std(aucs),
            "eer_user_mean": np.mean(eers), "eer_user_sd": np.std(eers), "auc_global": ga, "eer_global": ge,
            "enrol_blocks": len(ue), "test_blocks": len(ut)}


def repo_reference() -> list[dict]:
    rows = []
    for k in BLOCKS:
        r = pd.read_csv(REPO / "results" / f"roc_{k}.csv")
        fpr, tpr = r.FPR.to_numpy(), r.TPR.to_numpy()
        i = np.argmin(np.abs((1 - tpr) - fpr))
        rows.append({"variant": "repo (shipped model, results/roc_k.csv)", "blocks": k, "auc_global": np.trapezoid(tpr, fpr),
                     "eer_global": 0.5 * (fpr[i] + 1 - tpr[i])})
    return rows


# ---------------------------------------------------------------- main
def run_variant(name: str, seed: int, device: str) -> list[dict]:
    print(f"== variant {name}", flush=True)
    if name == "c":
        by, d, meta = our_blocks()
        train_users = {u for u in meta.user.unique() if int(u.replace("user", "")) in TRAIN_USERS}
        model = train_fcn(d, meta, train_users, device, seed, epochs=30)
        enrol_X, enrol_y = by["3min"]
        test_X, test_y = by["1min"]
    else:
        layout = "channels" if name == "a2" else "official"
        (x3, y3), (x1, y1) = official_blocks("3min", layout), official_blocks("1min", layout)
        tr3, tr1 = np.isin(y3, TRAIN_USERS), np.isin(y1, TRAIN_USERS)
        model = fit(np.concatenate([x3[tr3], x1[tr1]]), np.concatenate([y3[tr3], y1[tr1]]), device, seed,
                    "official" if name == "b" else "ours")
        enrol_X, enrol_y, test_X, test_y = x3, y3, x1, y1
    ev3, ev1 = np.isin(enrol_y, EVAL_USERS), np.isin(test_y, EVAL_USERS)
    enrol = (features(model, enrol_X[ev3], device), enrol_y[ev3])
    test = (features(model, test_X[ev1], device), test_y[ev1])
    rows = []
    for k in BLOCKS:
        r = evaluate(enrol, test, k, seed) | {"variant": name}
        rows.append(r)
        print(f"  k={k}: AUC user {r['auc_user_mean']:.3f} ± {r['auc_user_sd']:.3f}, EER user {r['eer_user_mean']:.3f}; "
              f"global AUC {r['auc_global']:.3f}, EER {r['eer_global']:.3f}", flush=True)
    return rows


def summarize() -> None:
    """Mean, SD and 95% t half-width over the seeds in results/fcn_check/fcn_check_seed*.csv."""
    from scipy import stats

    runs = pd.concat([pd.read_csv(f).assign(seed=int(f.stem.split("seed")[1])) for f in sorted(OUT.glob("fcn_check_seed*.csv"))])
    repo = runs[runs.variant.str.startswith("repo")].drop_duplicates(["blocks"])[["blocks", "auc_global", "eer_global"]]
    runs = runs[~runs.variant.str.startswith("repo")]
    rows = []
    for (variant, k), g in runs.groupby(["variant", "blocks"]):
        row = {"variant": variant, "blocks": k, "seeds": len(g)}
        for m in ("auc_global", "eer_global", "auc_user_mean", "eer_user_mean"):
            v = g[m].to_numpy()
            row |= {f"{m}": v.mean(), f"{m}_sd": v.std(ddof=1),
                    f"{m}_hw95": stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))}
        rows.append(row)
    out = pd.DataFrame(rows).merge(repo.rename(columns={"auc_global": "repo_auc_global", "eer_global": "repo_eer_global"}),
                                   on="blocks")
    out.round(4).to_csv(OUT / "fcn_check_summary.csv", index=False)
    print(out[["variant", "blocks", "seeds", "auc_global", "auc_global_hw95", "repo_auc_global", "eer_global",
               "repo_eer_global", "auc_user_mean", "eer_user_mean"]].round(3).to_string(index=False))
    print(f"-> {(OUT / 'fcn_check_summary.csv').relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="*", default=["a", "a2", "b", "c"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--summarize", action="store_true", help="only summarize the existing seed files")
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = repo_reference()
    for name in args.variants:
        rows += run_variant(name, args.seed, device)
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    cols = ["variant", "blocks", "users", "auc_user_mean", "auc_user_sd", "eer_user_mean", "eer_user_sd", "auc_global",
            "eer_global", "enrol_blocks", "test_blocks"]
    path = OUT / f"fcn_check_seed{args.seed}.csv"
    frame[cols].round(4).to_csv(path, index=False)
    print(f"-> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
