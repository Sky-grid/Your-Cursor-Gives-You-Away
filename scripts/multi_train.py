"""Next step "strengthen the attacker set": train the neural encoder on several datasets.

Encoders with the same architecture (metric_attack.train); --encoders picks them, default the first three:
  findlater     trained on Findlater training users only, 25 epochs (as in all earlier results)
  multi         trained on Findlater + SapiMouse + Buffalo training users, 25 epochs
  multi_x2      the same data with twice the epochs (50)
  findlater_x2  Findlater training users only with twice the epochs (50): with findlater and multi it
                separates the amount of training data from the training budget
User splits (TRAIN_FRACTION, per seed) are drawn separately in each dataset; evaluation users
are never seen in training.

Evaluation (raw data, k = 25 movements per probe, 3 random draws), identical for every encoder:
  Buffalo held-out users (40%): s1->s2, s1->s3, s12->s3 (probe = chunk of 25 segments)
  Findlater held-out users (166): within task and cross task
Splits, probe draws (numpy generators restarted per encoder) and the training seed (torch.manual_seed and
the batch order in metric_attack.train) do not depend on which other encoders run in the process, so
encoders of the same seed run in separate processes are evaluated on the same users and probes. GPU
training is not bit-reproducible (cuDNN), so re-training an encoder gives slightly different numbers.

Inputs: cache/findlater/windows.pkl, cache/sapimouse/sequences.npz + sequence_meta.parquet,
cache/buffalo/raw_segments.pkl (cached segments only; the raw Buffalo logs are not read).
Outputs: results/phase7/multi_seed{N}.csv (default --encoders, no --tag), otherwise
results/phase7/multi_{tag}_seed{N}.csv; --tag is required with non-default --encoders.
--smoke: 20 training and 20 evaluation users per dataset, 1 epoch (2 for *_x2); output prefix smoke_
(about 1-2 min).

Usage: uv run python -I scripts/multi_train.py --seed N [--encoders NAME ...] [--tag TAG] [--smoke]
  e.g. --encoders findlater_x2 --tag fx2  ->  results/phase7/multi_fx2_seed{N}.csv
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lowpriority import lower  # noqa: E402

lower()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import metric_attack  # noqa: E402

from buffalo import K, PROTOCOLS, probe_chunks, raw_segments  # noqa: E402
from metric_attack import (TRAIN_FRACTION, embed, link, load, neural_scorer, protocols,  # noqa: E402
                           split_users, summarize, train)
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase7"
REPEATS = 3
ENCODERS = {  # name: (training data, epochs)
    "findlater": ("findlater", 25),
    "multi": ("multi", 25),
    "multi_x2": ("multi", 50),
    "findlater_x2": ("findlater", 50),
}
DEFAULT_ENCODERS = ["findlater", "multi", "multi_x2"]
SMOKE_USERS = 20


def first(users: set[str], n: int = SMOKE_USERS) -> set[str]:
    """--smoke: the first n users (sorted) of a split."""
    return set(sorted(users)[:n])


def findlater_eval(z: np.ndarray, meta: pd.DataFrame, eval_users: set[str], seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    sub = meta[meta.user.isin(eval_users)]
    out = []
    for protocol, group, gallery_mask, probe_mask in protocols("findlater", sub):
        gallery = sub[gallery_mask.loc[sub.index]]
        counts = gallery.user.value_counts()
        enrolled = set(counts[counts >= 5].index)
        gallery = gallery[gallery.user.isin(enrolled)]
        probes = sub[probe_mask.loc[sub.index] & sub.user.isin(enrolled)]
        probes = probes.groupby("session").filter(lambda p: len(p) >= 5)
        users, scorer = neural_scorer(z, gallery)
        for repeat in range(REPEATS):
            out.append(summarize(link(scorer, users, probes, K, rng), protocol=protocol, group=group,
                                 repeat=repeat, chance=1 / len(users)))
    return out


def buffalo_eval(z: np.ndarray, meta: pd.DataFrame, eval_users: set[str], seed: int) -> list[dict]:
    rows = meta[meta.user.isin(eval_users) & meta.ok]
    out = []
    for protocol, enrol, probe_idx in PROTOCOLS:
        gallery = rows[rows.session_idx.isin(enrol)]
        probes = rows[rows.session_idx == probe_idx].copy()
        probes["session"] = probe_chunks(probes)
        probes = probes.groupby("session").filter(lambda p: len(p) >= K)
        users, scorer = neural_scorer(z, gallery)
        rng = np.random.default_rng(seed)
        for repeat in range(REPEATS):
            result = link(scorer, users, probes[probes.user.isin(set(users))], K, rng)
            result["kb_group"] = result.user.map(rows.groupby("user").kb_group.first())
            for group, part in [("all", result), *result.groupby("kb_group")]:
                out.append(summarize(part, protocol=protocol, group=group, repeat=repeat, chance=1 / len(users)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--encoders", nargs="+", choices=list(ENCODERS), default=DEFAULT_ENCODERS,
                        help="encoders to train and evaluate, in this order (default: %(default)s)")
    parser.add_argument("--tag", default="",
                        help="output results/phase7/multi_{tag}_seed{N}.csv; required with non-default --encoders")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny subset, 1 epoch (2 for *_x2); output prefixed smoke_")
    args = parser.parse_args()
    encoders = list(dict.fromkeys(args.encoders))
    if encoders != DEFAULT_ENCODERS and not args.tag:
        parser.error("--tag is required with non-default --encoders (multi_seed{N}.csv holds the default run)")
    out_path = OUT / (("smoke_" if args.smoke else "")
                      + (f"multi_{args.tag}_seed{args.seed}.csv" if args.tag else f"multi_seed{args.seed}.csv"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = time.time()

    f_raw, f_meta = windows()
    f_meta = f_meta.reset_index(drop=True)
    f_meta["user"] = f_meta["user"].astype(str)
    fx, fl, fok = to_sequences(f_raw)
    f_train = split_users(f_meta.user.unique(), TRAIN_FRACTION, args.seed)
    f_eval = set(f_meta.user.unique()) - f_train

    sx, sl, s_meta = load("sapimouse")
    s_train = split_users(s_meta.user.unique(), TRAIN_FRACTION, args.seed)

    b_raw, b_meta = raw_segments()
    b_meta = b_meta.reset_index(drop=True)
    bx, bl, bok = to_sequences(b_raw)
    b_meta["ok"] = bok
    b_train = split_users(b_meta.user.unique(), TRAIN_FRACTION, args.seed)
    b_eval = set(b_meta.user.unique()) - b_train
    if args.smoke:
        f_train, f_eval, s_train, b_train, b_eval = (first(u) for u in (f_train, f_eval, s_train, b_train, b_eval))
        print("smoke: ", end="")
    print(f"train users: findlater {len(f_train)}, sapimouse {len(s_train)}, buffalo {len(b_train)}; "
          f"buffalo eval {len(b_eval)}", flush=True)

    fm = f_meta.user.isin(f_train).to_numpy() & fok
    sm = s_meta.user.isin(s_train).to_numpy()
    bm = b_meta.user.isin(b_train).to_numpy() & bok
    data = {"findlater": (fx[fm], fl[fm], ("F" + f_meta.user[fm]).to_numpy())}
    if any(ENCODERS[name][0] == "multi" for name in encoders):
        data["multi"] = (np.concatenate([fx[fm], sx[sm], bx[bm]]), np.concatenate([fl[fm], sl[sm], bl[bm]]),
                         np.concatenate([("F" + f_meta.user[fm]).to_numpy(), ("S" + s_meta.user[sm]).to_numpy(),
                                         b_meta.user[bm].to_numpy()]))
    records = []
    for name in encoders:
        source, epochs = ENCODERS[name]
        x, length, labels = data[source]
        if args.smoke:
            epochs //= 25
        t0 = time.time()
        metric_attack.EPOCHS = epochs
        model = train(x, length, labels, device, args.seed)
        zf = np.zeros((len(f_raw), 128), dtype=np.float32)
        zf[fok] = embed(model, fx[fok], fl[fok], device)
        zb = np.zeros((len(b_raw), 128), dtype=np.float32)
        zb[bok] = embed(model, bx[bok], bl[bok], device)
        for r in findlater_eval(zf, f_meta[fok], f_eval, args.seed):
            records.append(r | {"dataset": "findlater", "model": name, "train_n": len(labels), "seed": args.seed})
        for r in buffalo_eval(zb, b_meta, b_eval, args.seed):
            records.append(r | {"dataset": "buffalo", "model": name, "train_n": len(labels), "seed": args.seed})
        frame = pd.DataFrame(records)
        OUT.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out_path, index=False)
        view = frame[(frame.model == name) & (frame.group != "same") & (frame.group != "switched")]
        print(f"== {name} ({len(labels)} sequences, {(time.time() - t0) / 60:.1f} min)\n"
              f"{view.groupby(['dataset', 'protocol']).top1.mean().round(3).to_string()}", flush=True)
    print(f"total {(time.time() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
