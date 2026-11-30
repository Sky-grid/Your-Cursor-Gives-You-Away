"""Stronger, open-set linkage attacker: a neural embedding trained with a CosFace loss.

The encoder is trained on one set of users and evaluated on users it has never seen, so the
attack is open-set: a new user is enrolled only by averaging their gallery embeddings, and
probe sessions are linked by cosine similarity to those enrolment centroids.

Splits: each training dataset's users are split TRAIN_FRACTION / rest with a fixed seed.
DFL (21 users) is evaluation-only.

Protocols (evaluated on held-out users only)
  findlater-within  enrol on block 0 of a task, probe block 1 of the same task
  findlater-cross   enrol on the other three tasks, probe each block of the held-out task
  sapimouse         enrol on the 3-minute session, probe the 1-minute session
  dfl               enrol on the first recording day, probe later sessions by day gap
Metrics: Top-1/Top-5 identification among the evaluated users, and EER over all
probe-vs-enrolment scores. The shrinkage-LDA attacker from phase 0 is re-run on exactly the
same evaluation users and splits for comparison.

Usage: uv run python -I scripts/metric_attack.py --train findlater [sapimouse] --tag NAME [--seed N]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import roc_curve
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from linkage_baseline import prepare as prepare_trials  # noqa: E402
from linkage_free import prepare as prepare_segments  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase1"
SEED = 20261009
TRAIN_FRACTION = 0.6
EMBED = 128
EPOCHS = 25
BATCH = 512
LR = 1e-3
SCALE, MARGIN = 30.0, 0.35
PROBE_K = [1, 5, 10, 25]
REPEATS = 5
TASKS = ["Pointing", "Dragging", "Steering", "Crossing"]
GAP_BINS = [(-1, 0, "same day"), (1, 3, "1-3 days"), (4, 14, "4-14 days"), (15, 10**4, ">14 days")]
MIN_GALLERY, MIN_PROBE = 5, 10


# ---------------------------------------------------------------- data

def load(name: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    cache = ROOT / "cache" / name
    arrays = np.load(cache / "sequences.npz")
    meta = pd.read_parquet(cache / "sequence_meta.parquet")
    meta["user"] = meta["user"].astype(str)
    return arrays["x"].astype(np.float32), arrays["length"].astype(np.int64), meta


def split_users(users: np.ndarray, fraction: float, seed: int) -> set[str]:
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.sort(users))
    return set(shuffled[: int(round(fraction * len(shuffled)))])


# ---------------------------------------------------------------- model

class Encoder(nn.Module):
    def __init__(self, channels: int = 6, hidden: int = 128, embed: int = EMBED) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(channels, 64, 5, padding=2), nn.GELU(), nn.BatchNorm1d(64),
            nn.Conv1d(64, hidden, 5, padding=2), nn.GELU(), nn.BatchNorm1d(hidden))
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(4 * hidden + 1, 256), nn.GELU(), nn.Linear(256, embed))

    def forward(self, x: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        mask = (torch.arange(h.shape[1], device=h.device)[None, :] < length[:, None]).unsqueeze(-1)
        mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        peak = h.masked_fill(~mask, -1e4).max(1).values
        duration = torch.log(length.float().clamp(min=1)).unsqueeze(1) / 5
        return nn.functional.normalize(self.head(torch.cat([mean, peak, duration], 1)), dim=1)


class CosFace(nn.Module):
    def __init__(self, classes: int, embed: int = EMBED) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(classes, embed) * 0.01)

    def forward(self, z: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        logits = z @ nn.functional.normalize(self.weight, dim=1).T
        logits = logits - MARGIN * nn.functional.one_hot(label, logits.shape[1])
        return nn.functional.cross_entropy(SCALE * logits, label)


def train(x: np.ndarray, length: np.ndarray, labels: np.ndarray, device: str, seed: int) -> Encoder:
    torch.manual_seed(seed)
    classes, y = np.unique(labels, return_inverse=True)
    model, loss_fn = Encoder().to(device), CosFace(len(classes)).to(device)
    params = [*model.parameters(), *loss_fn.parameters()]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)
    steps = EPOCHS * int(np.ceil(len(y) / BATCH))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=steps)
    xt, lt, yt = torch.from_numpy(x), torch.from_numpy(length), torch.from_numpy(y)
    rng = np.random.default_rng(seed)
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(y))
        total = 0.0
        for start in range(0, len(order), BATCH):
            index = torch.from_numpy(order[start:start + BATCH])
            z = model(xt[index].to(device), lt[index].to(device))
            loss = loss_fn(z, yt[index].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(index)
        if epoch % 5 == 4 or epoch == EPOCHS - 1:
            print(f"  epoch {epoch + 1}: loss {total / len(y):.3f}", flush=True)
    return model


@torch.no_grad()
def embed(model: Encoder, x: np.ndarray, length: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    out = []
    for start in range(0, len(x), 4096):
        out.append(model(torch.from_numpy(x[start:start + 4096]).to(device),
                         torch.from_numpy(length[start:start + 4096]).to(device)).cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- linkage

def eer(genuine: np.ndarray, impostor: np.ndarray) -> float:
    scores = np.concatenate([genuine, impostor])
    truth = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
    fpr, tpr, _ = roc_curve(truth, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def link(scores_of, gallery_users: list[str], probes: pd.DataFrame, k: int,
         rng: np.random.Generator) -> pd.DataFrame:
    """scores_of(rows) -> score per gallery user. Returns rank and scores per probe session."""
    users = np.array(gallery_users)
    out = []
    for session, part in probes.groupby("session"):
        rows = part if len(part) <= k else part.sample(k, random_state=int(rng.integers(1e9)))
        score = scores_of(rows)
        truth = part.user.iloc[0]
        own = int(np.where(users == truth)[0][0])
        rank = int((score > score[own]).sum()) + 1
        out.append({"session": session, "user": truth, "rank": rank, "genuine": score[own],
                    "impostor": np.delete(score, own)})
    return pd.DataFrame(out)


def neural_scorer(z: np.ndarray, gallery: pd.DataFrame):
    users = sorted(gallery.user.unique())
    centroids = np.stack([z[gallery.index[gallery.user == u]].mean(0) for u in users])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

    def scores_of(rows: pd.DataFrame) -> np.ndarray:
        probe = z[rows.index].mean(0)
        return centroids @ (probe / np.linalg.norm(probe))
    return users, scores_of


def lda_scorer(features: pd.DataFrame, columns: list[str], gallery_keys: pd.DataFrame,
               key: list[str]):
    """LDA trained on the gallery rows; sequences and feature rows are matched by key."""
    rows = features.merge(gallery_keys[key].drop_duplicates(), on=key)
    model = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    model.fit(rows[columns].to_numpy(), rows.user.to_numpy())
    users = list(model.classes_)
    matrix = features[columns].to_numpy()
    position = {k: i for i, k in enumerate(features[key].itertuples(index=False, name=None))}

    def scores_of(probe_rows: pd.DataFrame) -> np.ndarray:
        index = [position[k] for k in probe_rows[key].itertuples(index=False, name=None)
                 if k in position]
        if not index:
            return np.zeros(len(users))
        return model.predict_log_proba(matrix[index]).mean(0)
    return users, scores_of


def summarize(result: pd.DataFrame, **labels: object) -> dict[str, object]:
    genuine = result.genuine.to_numpy()
    impostor = np.concatenate(result.impostor.to_numpy())
    per_user = result.groupby("user")["rank"]
    return labels | {
        "probes": len(result), "users": result.user.nunique(),
        "top1": float((result["rank"] == 1).mean()), "top5": float((result["rank"] <= 5).mean()),
        "top1_macro": float(per_user.apply(lambda r: (r == 1).mean()).mean()),
        "eer": eer(genuine, impostor),
    }


# ---------------------------------------------------------------- protocols

def protocols(name: str, meta: pd.DataFrame) -> list[tuple[str, str, pd.Series, pd.Series]]:
    """(protocol, subgroup, gallery mask, probe mask) on evaluation users."""
    if name == "findlater":
        out = [("findlater-within", t, (meta.task == t) & (meta.block == 0),
                (meta.task == t) & (meta.block == 1)) for t in TASKS]
        out += [("findlater-cross", t, meta.task != t, meta.task == t) for t in TASKS]
        return out
    if name == "sapimouse":
        return [("sapimouse", "3min->1min", meta.session_kind == "3min", meta.session_kind == "1min")]
    first = meta.groupby("user").session_date.transform("min")
    gap = (pd.to_datetime(meta.session_date) - pd.to_datetime(first)).dt.days
    day0 = meta[gap == 0]
    held = day0.groupby("user").session.agg(lambda s: sorted(s.unique())[-1]
                                            if s.nunique() > 1 else None).dropna()
    held_mask = meta.session.isin(set(held))
    gallery = (gap == 0) & ~held_mask
    out = []
    for low, high, label in GAP_BINS:
        probe = ((gap >= low) & (gap <= high) & (gap > 0)) | (held_mask if low < 0 else False)
        out.append(("dfl", label, gallery, probe & ~gallery))
    return out


def evaluate(name: str, z: np.ndarray, meta: pd.DataFrame, eval_users: set[str],
             rng: np.random.Generator) -> list[dict[str, object]]:
    meta = meta[meta.user.isin(eval_users)]
    if name == "findlater":
        feats, columns = prepare_trials(pd.read_parquet(ROOT / "cache" / name / "features_r60.parquet"))
        key = ["user", "task", "block", "trial"]
    else:
        feats, columns = prepare_segments(pd.read_parquet(ROOT / "cache" / name / "segments.parquet"))
        key = ["user", "session", "segment"]
    feats["user"] = feats["user"].astype(str)
    feats = feats[feats.user.isin(eval_users)]
    records = []
    for protocol, group, gallery_mask, probe_mask in protocols(name, meta):
        gallery = meta[gallery_mask.loc[meta.index]]
        counts = gallery.user.value_counts()
        enrolled = set(counts[counts >= MIN_GALLERY].index)
        gallery = gallery[gallery.user.isin(enrolled)]
        probes = meta[probe_mask.loc[meta.index] & meta.user.isin(enrolled)]
        probes = probes.groupby("session").filter(lambda p: len(p) >= (MIN_PROBE if name != "findlater" else 5))
        if probes.empty:
            continue
        attackers = {"neural": neural_scorer(z, gallery),
                     "lda": lda_scorer(feats[feats.user.isin(enrolled)], columns, gallery, key)}
        for attacker, (users, scorer) in attackers.items():
            probes_known = probes[probes.user.isin(set(users))]
            for k in PROBE_K:
                for repeat in range(REPEATS):
                    result = link(scorer, users, probes_known, k, rng)
                    records.append(summarize(result, dataset=name, protocol=protocol, group=group,
                                             attacker=attacker, k=k, repeat=repeat,
                                             enrolled=len(users), chance=1 / len(users)))
        print(f"  {protocol}:{group} enrolled={len(enrolled)} probes={probes.session.nunique()}",
              flush=True)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", nargs="+", default=["findlater"])
    parser.add_argument("--eval", nargs="+", default=["findlater", "sapimouse", "dfl"])
    parser.add_argument("--tag", default="run")
    parser.add_argument("--seed", type=int, default=SEED, help="user split and training seed")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {name: load(name) for name in sorted(set(args.train) | set(args.eval))}
    train_users = {name: split_users(meta.user.unique(), TRAIN_FRACTION if name != "dfl" else 0.0, args.seed)
                   for name, (_x, _l, meta) in data.items()}
    xs, ls, labels = [], [], []
    for name in args.train:
        x, length, meta = data[name]
        mask = meta.user.isin(train_users[name]).to_numpy()
        xs.append(x[mask])
        ls.append(length[mask])
        labels.append((name + ":" + meta.user[mask]).to_numpy())
    started = time.time()
    print(f"training on {args.train}: {sum(len(v) for v in labels)} sequences, "
          f"{sum(len(set(v)) for v in labels)} users ({device})", flush=True)
    model = train(np.concatenate(xs), np.concatenate(ls), np.concatenate(labels), device, args.seed)
    rng = np.random.default_rng(args.seed)
    records = []
    for name in args.eval:
        x, length, meta = data[name]
        eval_users = set(meta.user.unique()) - train_users[name]
        print(f"evaluating {name}: {len(eval_users)} held-out users", flush=True)
        records += evaluate(name, embed(model, x, length, device), meta, eval_users, rng)
    OUT.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(records).assign(seed=args.seed)
    result.to_csv(OUT / f"metric_attack_{args.tag}.csv", index=False)
    (OUT / f"metric_attack_{args.tag}.json").write_text(json.dumps(
        {"train": args.train, "eval": args.eval, "seed": args.seed, "train_fraction": TRAIN_FRACTION,
         "epochs": EPOCHS, "minutes": round((time.time() - started) / 60, 1),
         "torch": torch.__version__}, indent=2))
    view = (result.groupby(["dataset", "protocol", "attacker", "k"])
            [["top1", "top5", "top1_macro", "eer", "chance"]].mean().round(3))
    print(view.to_string())


if __name__ == "__main__":
    main()
