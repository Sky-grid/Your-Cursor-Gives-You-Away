"""Priority 4a: linkage risk and defense effect by pointing device (Findlater, held-out users).

Device groups from the questionnaire (SelfReportPointingDevice, DESKTOP rows):
  mouse     optical or mechanical mouse
  touchpad  touchpad
  (trackball, joystick and other are reported but too few to compare)

Two views
  mixed        all held-out users are enrolled together (the realistic case); per-probe results
               are split by the probe owner's device.
  homogeneous  only users of one device are enrolled, with the same number of users for each
               device (the number of held-out touchpad users; mouse users subsampled, 5 draws).
               This removes "different device, easy to tell apart" shortcuts.

--part a1  raw data; attackers: neural (ours, 25 epochs) and SapiMouse FCN (static)
--part a2  adaptive neural attacker on downsample 4 Hz and canonical K = 0 (alpha = 1)

Inputs: cache/findlater/windows.pkl (via privacy_utility.windows) and the Findlater questionnaire
(data/findlater/ParticipantQuestionnaireData N=735.csv).
Output: results/phase4/device_{part}_seed{N}.csv, one row per view, gallery, draw, protocol, task, repeat
and probe-owner device (Top-1, Top-5, EER, users, enrolled, chance).

Options
  --save-preds  also write one row per probe, both views -> results/phase4/device_preds_{part}_seed{N}.csv:
                seed, method, strength, attacker, view, gallery, draw, protocol, group (task), repeat, session,
                owner, owner_device, predicted_user (top-1 gallery user), predicted_device, rank, correct
                (rank == 1, as in Top-1), enrolled (gallery size), enrolled_same_device (enrolled users with
                the owner's device, the owner included). The attackers are re-trained and GPU training is
                not bit-reproducible, so the summary of this run goes to device_rerun_{part}_seed{N}.csv and
                the existing device_{part}_seed{N}.csv is not touched. Read by scripts/device_errors.py.
  --smoke       pipeline check: 30 training users, 26 evaluation users (8 touchpad, 16 mouse, 2 other),
                1 epoch for both attackers; every output gets the prefix smoke_ (about 1-2 min).

Usage: uv run python -I scripts/device_split.py --part a1|a2 --seed N [--save-preds] [--smoke]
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

import metric_attack  # noqa: E402
from anonymize import apply  # noqa: E402
from metric_attack import TRAIN_FRACTION, embed, eer, link, neural_scorer, protocols, split_users  # noqa: E402
from prior_attackers import FcnScorer, diffs, train_fcn  # noqa: E402
from privacy_utility import to_sequences, windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase4"
K, REPEATS, DRAWS = 25, 3, 5
DEVICE = {"optical mouse": "mouse", "mechanical mouse": "mouse", "touchpad": "touchpad"}
SMOKE_TRAIN, SMOKE_EVAL = 30, {"touchpad": 8, "mouse": 16, "other": 2}


def devices() -> pd.Series:
    q = pd.read_csv(ROOT / "data" / "findlater" / "ParticipantQuestionnaireData N=735.csv")
    q = q[q.DeviceType == "DESKTOP"]
    return q.set_index(q.ParticipantId.astype(str)).SelfReportPointingDevice.map(DEVICE).fillna("other")


def probe_rows(result: pd.DataFrame, users: list[str], device_of: pd.Series, **labels: object) -> list[dict]:
    """One row per probe of a link() result: owner, top-1 gallery user and their devices.

    link() keeps the owner's score and the impostor scores (owner removed), so the full score vector
    is restored by putting the owner's score back at its gallery position. A probe with rank 1 is
    counted as correct (ties included, as in Top-1) and its prediction is the owner.
    """
    names = np.array(users)
    position = {u: i for i, u in enumerate(users)}
    enrolled_devices = pd.Series(users).map(device_of).value_counts()
    out = []
    for r in result.itertuples(index=False):
        if r.rank == 1:
            predicted = r.user
        else:
            score = np.insert(r.impostor, position[r.user], r.genuine)
            predicted = str(names[int(np.argmax(score))])
        out.append(labels | {"session": r.session, "owner": r.user, "owner_device": r.device,
                             "predicted_user": predicted, "predicted_device": device_of.get(predicted),
                             "rank": r.rank, "correct": r.rank == 1, "enrolled": len(users),
                             "enrolled_same_device": int(enrolled_devices.get(r.device, 0))})
    return out


def per_probe(scorer_for, rows: pd.DataFrame, eval_users: set[str], seed: int, view: str,
              device_of: pd.Series, preds: list[dict] | None = None) -> list[dict]:
    """Per-probe ranks and scores for one view; returns summary rows per device group.

    With `preds`, one row per probe is appended to it as well (see probe_rows)."""
    sub = rows[rows.user.isin(eval_users)]
    out = []
    galleries: list[tuple[str, int, set[str]]] = []
    if view == "mixed":
        galleries.append(("all", 0, set(sub.user.unique())))
    else:
        rng = np.random.default_rng(seed)
        touch = sorted(u for u in sub.user.unique() if device_of.get(u) == "touchpad")
        mice = sorted(u for u in sub.user.unique() if device_of.get(u) == "mouse")
        galleries.append(("touchpad", 0, set(touch)))
        for draw in range(DRAWS):
            galleries.append(("mouse", draw, set(rng.choice(mice, size=len(touch), replace=False))))
    for gallery_name, draw, users_in in galleries:
        part_rows = sub[sub.user.isin(users_in)]
        for protocol, group, gallery_mask, probe_mask in protocols("findlater", part_rows):
            gallery = part_rows[gallery_mask.loc[part_rows.index]]
            counts = gallery.user.value_counts()
            enrolled = set(counts[counts >= 5].index)
            gallery = gallery[gallery.user.isin(enrolled)]
            probes = part_rows[probe_mask.loc[part_rows.index] & part_rows.user.isin(enrolled)]
            probes = probes.groupby("session").filter(lambda p: len(p) >= 5)
            users, scores_of = scorer_for(gallery)
            probes = probes[probes.user.isin(set(users))]
            rng = np.random.default_rng(seed)
            for repeat in range(REPEATS):
                result = link(scores_of, users, probes, K, rng)
                result["device"] = result.user.map(device_of)
                if preds is not None:
                    preds.extend(probe_rows(result, users, device_of, view=view, gallery=gallery_name,
                                            draw=draw, protocol=protocol, group=group, repeat=repeat))
                for dev, part in result.groupby("device"):
                    impostor = np.concatenate(part.impostor.to_numpy())
                    out.append({"view": view, "gallery": gallery_name, "draw": draw,
                                "protocol": protocol, "group": group, "repeat": repeat,
                                "device": dev, "probes": len(part), "users": part.user.nunique(),
                                "enrolled": len(users), "chance": 1 / len(users),
                                "top1": float((part["rank"] == 1).mean()),
                                "top5": float((part["rank"] <= 5).mean()),
                                "eer": eer(part.genuine.to_numpy(), impostor)})
    return out


def train_neural(x, length, labels, mask, device, seed):
    return metric_attack.train(x[mask], length[mask], labels[mask], device, seed)


def smoke_users(train_users: set[str], eval_users: set[str], device_of: pd.Series) -> tuple[set[str], set[str]]:
    """--smoke: the first users (sorted) of the seed's split; evaluation users per device."""
    evals: set[str] = set()
    for dev, n in SMOKE_EVAL.items():
        evals |= set(sorted(u for u in eval_users if device_of.get(u) == dev)[:n])
    return set(sorted(train_users)[:SMOKE_TRAIN]), evals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["a1", "a2"], required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-preds", action="store_true",
                        help="also write per-probe predictions (device_preds_{part}_seed{N}.csv); the summary "
                             "then goes to device_rerun_{part}_seed{N}.csv")
    parser.add_argument("--smoke", action="store_true",
                        help="tiny subset and 1 epoch; outputs prefixed smoke_")
    args = parser.parse_args()
    prefix = "smoke_" if args.smoke else ""
    summary_path = OUT / f"{prefix}device{'_rerun' if args.save_preds else ''}_{args.part}_seed{args.seed}.csv"
    preds_path = OUT / f"{prefix}device_preds_{args.part}_seed{args.seed}.csv"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_of = devices()
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    missing = set(meta.user.unique()) - set(device_of.index)
    if missing:
        sys.exit(f"{len(missing)} users have no questionnaire device")
    train_users = split_users(meta.user.unique(), TRAIN_FRACTION, args.seed)
    eval_users = set(meta.user.unique()) - train_users
    fcn_options = {}
    if args.smoke:
        train_users, eval_users = smoke_users(train_users, eval_users, device_of)
        keep = np.flatnonzero(meta.user.isin(train_users | eval_users).to_numpy())
        raw = [raw[i] for i in keep]
        meta = meta.loc[keep].reset_index(drop=True)
        metric_attack.EPOCHS = 1
        fcn_options = {"epochs": 1}
        print(f"smoke: {len(train_users)} training users, {len(eval_users)} evaluation users, "
              f"{len(meta)} windows", flush=True)
    is_train = meta.user.isin(train_users).to_numpy()
    labels = meta.user.to_numpy()
    records = []
    preds: list[dict] | None = [] if args.save_preds else None

    def run(moves, method, strength, attackers):
        x, length, ok = to_sequences(moves)
        seq_meta = meta.loc[np.flatnonzero(ok)].reset_index(drop=True)
        for name, kind in attackers:
            if kind == "neural":
                model = train_neural(x, length, labels, is_train & ok, device, args.seed)
                z = embed(model, x[ok], length[ok], device)
                scorer_for, rows = (lambda g, z=z: neural_scorer(z, g)), seq_meta
            else:
                d = diffs(moves)
                model = train_fcn(d, meta, train_users, device, args.seed, **fcn_options)

                def scorer_for(g, model=model, d=d):
                    s = FcnScorer(model, d, g, device)
                    return s.users, s
                rows = meta
            tags = {"method": method, "strength": strength, "attacker": name, "seed": args.seed}
            for view in ("mixed", "homogeneous"):
                view_preds: list[dict] | None = [] if preds is not None else None
                for r in per_probe(scorer_for, rows, eval_users, args.seed, view, device_of, view_preds):
                    records.append(r | tags)
                if preds is not None:
                    preds.extend(tags | r for r in view_preds)
            pd.DataFrame(records).to_csv(summary_path, index=False)
            if preds is not None:
                pd.DataFrame(preds).to_csv(preds_path, index=False)
            print(f"  {method} {strength} {name} done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "a1":
        run(raw, "none", 0.0, [("neural", "neural"), ("fcn", "fcn")])
    else:
        for method, strength in (("downsample", 4.0), ("canonical", 1.0)):
            rng = np.random.default_rng(args.seed)
            moves = [apply(method, strength, t, x, y, rng) for t, x, y in raw]
            run(moves, method, strength, [("neural_adaptive", "neural")])
    frame = pd.DataFrame(records)
    print(frame.groupby(["method", "attacker", "view", "gallery", "protocol", "device"])
          [["top1", "eer", "users"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
