"""Tolerance canonicalization (Findlater): motor canonicalization (K = 0) with end points and durations
perturbed within a throughput tolerance, per movement and per session. Stage 1 = calibration + smoke.

Why: under K = 0 every released movement is fixed by where and when it starts and ends, so an attacker
can rebuild the K = 0 release from any defense that keeps those quantities exactly; such a defense
cannot leave less risk than K = 0 (9.8% on Findlater). Going lower means perturbing end points and
durations, which pointing analyses use. This script perturbs them only as far as a tolerance on
throughput allows (user decision 2026-12-04: median per-user throughput relative error <= 5%,
the same tp_rel_err as in attr_session_norm.py / phase-2 utility tables).

Transform (start point and start time kept exactly; output on a uniform 60 Hz clock):
  duration'  = duration * exp(N(0, sd)) * S_session,   S_session = exp(N(0, ss)) drawn once per session
  end'       = end + N(0, se^2 I) + O_session,          O_session ~ N(0, se^2 I) once per session (if ss > 0)
  path       = minimum-jerk curve from start to end' over duration' (as canonical(alpha = 1))
With se = sd = ss = 0 it equals canonical(t, x, y, 1.0), i.e. the k0 condition (checked in --selftest).
Session-level draws are used because per-movement noise averages out over a probe of 25 movements.

Stage 1 (this script):
  1. calibration: tp_rel_err, mt_err_ms, endpoint_px for every grid point (CPU only)
  2. study conclusions (L3 preserved / reversed / preserved_large, as attr_session_norm.py)
  3. risk on conditions within the tolerance (plus raw and k0): adaptive neural encoder and adaptive LDA,
     the two families that set R on canonicalized data (argmax k0 = LDA), within/cross protocols
Not yet: CCS SVM, SapiMouse FCN, the strong set, L1/L2 fidelity, long-term datasets (stage 2, after review).

Outputs (results/phase10/, never overwritten): tol_canon_utility{tag}.csv, tol_canon_effects{tag}.csv,
  tol_canon_summary{tag}.csv, tol_canon_risk{tag}.csv.

Usage (desktop, from the project folder):
  uv run python -I -W ignore scripts/tol_canon.py --selftest
  uv run python -I -W ignore scripts/tol_canon.py --tag _s1 --seeds 1
  reduced stage 2 (desktop, 2026-12-05; risk only, k0 always included):
  uv run python -I -W ignore scripts/tol_canon.py --tag _s2r --seeds 1 2 3 4 5 \
      --risk-only tol_e2_d0.05_s0 tol_e2_d0.2_s0.05
  stage 2 confirmation splits (desktop, 2026-12-05; points chosen on splits 1-5 by the approved rule, measured on
  new splits 6-10, tolerance rechecked on every release; pass the sweep grid so the names exist):
  uv run python -I -W ignore scripts/tol_canon.py --tag _confirm --seeds 6 7 8 9 10 --tp-check --lda-first \
      --se 0 1 2 3 4 --sd 0 0.05 0.1 0.2 0.3 --ss 0 0.025 0.05 0.075 0.1 \
      --risk-only tol_e1_d0.3_s0.05 tol_e0_d0_s0.1 tol_e0_d0.3_s0
"""

import argparse
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "phase10"
TOLERANCE = 0.05  # median per-user throughput relative error
SE = [2.0, 4.0, 8.0]        # end-point noise (px), per movement; also the session offset scale
SD = [0.05, 0.10, 0.20]     # log-duration noise, per movement
SS = [0.0, 0.05, 0.10]      # log-duration scale, per session (0 = no session-level variation)
HZ = 60.0


def name_of(se: float, sd: float, ss: float) -> str:
    return f"tol_e{se:g}_d{sd:g}_s{ss:g}"


def tol_release(raw: list, sessions: np.ndarray, se: float, sd: float, ss: float, seed: int) -> list:
    """Release every movement as a minimum-jerk curve with perturbed end point and duration."""
    rng = np.random.default_rng(seed)
    scale, offset = {}, {}
    for s in pd.unique(sessions):
        scale[s] = float(np.exp(rng.normal(0, ss))) if ss > 0 else 1.0
        offset[s] = rng.normal(0, se, 2) if ss > 0 else np.zeros(2)
    out = []
    for (t, x, y), s in zip(raw, sessions, strict=True):
        duration = float(t[-1] - t[0])
        d2 = duration * (float(np.exp(rng.normal(0, sd))) if sd > 0 else 1.0) * scale[s]
        end = np.array([x[-1], y[-1]], dtype=float)
        if se > 0:
            end = end + rng.normal(0, se, 2) + offset[s]
        grid = np.arange(0.0, d2 + 1e-9, 1000.0 / HZ)
        if grid[-1] < d2:
            grid = np.append(grid, d2)
        tau = grid / d2 if d2 > 0 else np.zeros_like(grid)
        shape = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        out.append((t[0] + grid, x[0] + (end[0] - x[0]) * shape, y[0] + (end[1] - y[0]) * shape))
    return out


def selftest() -> None:
    """Zero perturbation must reproduce canonical(alpha = 1) (the k0 condition) exactly."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from anonymize import canonical  # noqa: PLC0415

    rng = np.random.default_rng(0)
    raw = []
    for _ in range(50):
        n = int(rng.integers(8, 80))
        t = np.cumsum(rng.uniform(5, 25, n))
        raw.append((t, np.cumsum(rng.normal(0, 3, n)), np.cumsum(rng.normal(0, 3, n))))
    sessions = np.array(["a"] * 25 + ["b"] * 25)
    mine = tol_release(raw, sessions, 0.0, 0.0, 0.0, 1)
    for (t, x, y), (t2, x2, y2) in zip(raw, mine, strict=True):
        ct, cx, cy = canonical(t, x, y, 1.0, rng)
        assert np.allclose(ct, t2) and np.allclose(cx, x2) and np.allclose(cy, y2)
    noisy = tol_release(raw, sessions, 4.0, 0.1, 0.05, 1)
    for (t, x, y), (t2, x2, y2) in zip(raw, noisy, strict=True):
        assert t2[0] == t[0] and x2[0] == x[0] and y2[0] == y[0]  # start kept exactly
    print("selftest ok: zero perturbation equals canonical(alpha = 1); start point and time kept")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--tag", default="")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--max-risk", type=int, default=8,
                        help="at most this many grid points within the tolerance go to the risk stage "
                             "(the strongest perturbations first)")
    # Added on the desktop 2026-12-05 for the reduced stage 2 (five splits for chosen points); default run unchanged.
    parser.add_argument("--risk-only", nargs="+", default=None, metavar="CONDITION",
                        help="skip calibration and L3; run only the risk stage for k0 and these conditions "
                             "(grid names such as tol_e2_d0.05_s0, or raw); writes tol_canon_risk{tag}.csv only")
    # Added on the desktop 2026-12-05 for the overnight sweep; the defaults keep the stage 1 grid and behaviour.
    parser.add_argument("--se", type=float, nargs="+", default=SE, help="end-point noise grid, px (default: SE)")
    parser.add_argument("--sd", type=float, nargs="+", default=SD, help="per-movement log-duration grid (default: SD)")
    parser.add_argument("--ss", type=float, nargs="+", default=SS, help="per-session log-duration grid (default: SS)")
    parser.add_argument("--l3-inside-only", action="store_true",
                        help="L3 only for raw, k0 and the grid points within the tolerance (large grids)")
    parser.add_argument("--lda-first", action="store_true",
                        help="risk stage: LDA for every seed and condition first, then the neural encoder, so a "
                             "partial run already has LDA (the family that sets R on k0) for every condition")
    parser.add_argument("--resume-from", default=None, metavar="TAG",
                        help="continue an interrupted run with this tag: take its risk-stage conditions from "
                             "tol_canon_summary{TAG}.csv, skip the (attacker, seed, condition) already in "
                             "tol_canon_risk{TAG}.csv, and write only the new rows to tol_canon_risk{tag}.csv "
                             "(the old files are not changed); pass the same grid and --max-risk as that run")
    # Added on the desktop 2026-12-05 for the stage 2 confirmation splits (rule approved 2026-12-05).
    parser.add_argument("--tp-check", action="store_true",
                        help="with --risk-only: recompute tp_rel_err, mt_err_ms and endpoint_px on the release of "
                             "every seed (the calibration uses seed 1 only) and write tol_canon_tpcheck{tag}.csv")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if not args.tag:
        parser.error("--tag is required")
    if args.tp_check and not args.risk_only:
        parser.error("--tp-check needs --risk-only")
    paths = {k: OUT / f"tol_canon_{k}{args.tag}.csv" for k in ("utility", "effects", "summary", "risk", "tpcheck")}
    if any(p.exists() for p in paths.values()):
        parser.error(f"outputs with tag {args.tag!r} exist in {OUT}; choose another --tag")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from lowpriority import lower  # noqa: PLC0415

    lower()
    import torch  # noqa: PLC0415

    from accessibility_utility import FEATS, participants, study_effects  # noqa: PLC0415
    from adaptive_lda_ccs import LdaScorer, evaluate, standardized_features  # noqa: PLC0415
    from anonymize import canonical  # noqa: PLC0415
    from metric_attack import TRAIN_FRACTION, embed, split_users, train  # noqa: PLC0415
    from privacy_utility import kinematics, privacy, throughput, to_sequences, windows  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    sessions = meta.session.to_numpy()
    people = participants()
    raw_end = np.array([[x[-1], y[-1]] for _t, x, y in raw])
    raw_mt = np.array([t[-1] - t[0] for t, _x, _y in raw])
    raw_tp = throughput(raw, meta)

    # 1-2. calibration and study conclusions for every grid point
    conditions = {"raw": raw, "k0": [canonical(t, x, y, 1.0, np.random.default_rng(0)) for t, x, y in raw]}
    for se, sd, ss in product(args.se, args.sd, args.ss):
        if se == sd == ss == 0:
            continue  # identical to k0
        conditions[name_of(se, sd, ss)] = (se, sd, ss)
    utility, effects = [], []
    # Releases are not kept in memory (a large grid would not fit): a grid point is re-drawn with
    # tol_release(seed=...), which is deterministic, so split 1 gets the same release as the calibration.
    done: set[tuple[str, int, str]] = set()
    if args.resume_from is not None:  # continue an interrupted run (2026-12-05): same conditions, new rows only
        old_summary = OUT / f"tol_canon_summary{args.resume_from}.csv"
        old_risk = OUT / f"tol_canon_risk{args.resume_from}.csv"
        if not old_summary.exists():
            parser.error(f"{old_summary.name} not found")
        summary = pd.read_csv(old_summary)
        inside = summary[summary.within_tolerance & ~summary.condition.isin(["raw", "k0"])]
        inside = inside.sort_values(["endpoint_px", "mt_err_ms"], ascending=False).head(args.max_risk)
        chosen = ["raw", "k0", *inside.condition]
        missing = [c for c in chosen if c not in conditions]
        if missing:
            parser.error(f"conditions of {args.resume_from!r} not in this grid: {missing[:5]}; pass the same grid")
        if old_risk.exists():
            old = pd.read_csv(old_risk)
            done = set(zip(old.attacker.fillna("lda"), old.seed.astype(int), old.condition, strict=True))
        print(f"resume from {args.resume_from!r}: {len(chosen)} conditions, {len(done)} (attacker, seed, condition) "
              f"done", flush=True)
    elif args.risk_only:  # reduced stage 2: no calibration or L3 (stage 1 has them); k0 is always the baseline
        unknown = [c for c in args.risk_only if c not in conditions]
        if unknown:
            parser.error(f"unknown conditions {unknown}; choose from {list(conditions)}")
        chosen = ["k0", *dict.fromkeys(c for c in args.risk_only if c != "k0")]
        if args.tp_check:  # the approved 5% tolerance, applied to the release of every seed (same formulas as step 1)
            checks = []
            for name in chosen:
                spec = conditions[name]
                if isinstance(spec, list):
                    continue
                for seed in args.seeds:
                    moves = tol_release(raw, sessions, *spec, seed=seed)
                    tp = throughput(moves, meta)
                    common = raw_tp.index.intersection(tp.index)
                    mt = np.array([t[-1] - t[0] for t, _x, _y in moves])
                    end = np.array([[x[-1], y[-1]] for _t, x, y in moves])
                    row = {"condition": name, "seed": seed,
                           "tp_rel_err": float((np.abs(tp[common] - raw_tp[common]) / raw_tp[common]).median()),
                           "mt_err_ms": float(np.abs(mt - raw_mt).mean()),
                           "endpoint_px": float(np.linalg.norm(end - raw_end, axis=1).mean())}
                    row["within_tolerance"] = row["tp_rel_err"] <= TOLERANCE
                    checks.append(row)
                    print(f"  tp check seed {seed} {name}: tp_rel_err {row['tp_rel_err']:.4f}", flush=True)
            pd.DataFrame(checks).to_csv(paths["tpcheck"], index=False)
    else:
        tps = {}
        for name, spec in conditions.items():  # 1. calibration (throughput, duration and end-point change)
            moves = spec if isinstance(spec, list) else tol_release(raw, sessions, *spec, seed=1)
            tp = throughput(moves, meta)
            common = raw_tp.index.intersection(tp.index)
            mt = np.array([t[-1] - t[0] for t, _x, _y in moves])
            end = np.array([[x[-1], y[-1]] for _t, x, y in moves])
            row = {"condition": name,
                   "tp_rel_err": float((np.abs(tp[common] - raw_tp[common]) / raw_tp[common]).median()),
                   "mt_err_ms": float(np.abs(mt - raw_mt).mean()),
                   "endpoint_px": float(np.linalg.norm(end - raw_end, axis=1).mean())}
            row["within_tolerance"] = name in ("raw", "k0") or row["tp_rel_err"] <= TOLERANCE
            utility.append(row)
            tps[name] = tp
            print(f"  {name}: tp_rel_err {row['tp_rel_err']:.3f}", flush=True)
        pd.DataFrame(utility).to_csv(paths["utility"], index=False)
        inside_names = {r["condition"] for r in utility if r["within_tolerance"]}
        for name, spec in conditions.items():  # 2. study conclusions (L3)
            if args.l3_inside_only and name not in inside_names:
                continue
            started = time.time()
            moves = spec if isinstance(spec, list) else tol_release(raw, sessions, *spec, seed=1)
            kin = kinematics(moves, meta)[FEATS].assign(user=meta.user.to_numpy(), task=meta.task.to_numpy())
            kin = kin.merge(tps[name].rename("tp").reset_index(), on="user", how="left").dropna(subset=FEATS)
            effects += [r | {"condition": name} for r in study_effects(kin, people)]
            print(f"  {name}: L3 ({time.time() - started:.0f} s)", flush=True)
        effects = pd.DataFrame(effects)
        effects.to_csv(paths["effects"], index=False)

        key = ["task", "measure", "predictor"]
        sig = effects[effects.condition == "raw"].set_index(key)
        sig = sig[sig.p < 0.05]
        summary = []
        for name, part in effects.groupby("condition", sort=False):
            part = part.set_index(key).loc[sig.index]
            part["p"] = part.p.fillna(1.0)
            same = np.sign(part.beta) == np.sign(sig.beta)
            kept = (part.p < 0.05) & same
            summary.append({"condition": name, "preserved": float(kept.mean()),
                            "reversed": float(((part.p < 0.05) & ~same).mean()),
                            "preserved_large": float(kept[sig.beta.abs() >= 0.3].mean())})
        utility_frame = pd.DataFrame(utility)  # every grid point, in grid order; L3 empty where not computed
        summary = utility_frame[["condition"]].merge(pd.DataFrame(summary), on="condition", how="left").merge(
            utility_frame, on="condition")
        summary.to_csv(paths["summary"], index=False)
        print(summary.round(3).to_string())

        # 3. risk: raw, k0 and the strongest grid points within the tolerance
        inside = summary[summary.within_tolerance & ~summary.condition.isin(["raw", "k0"])]
        inside = inside.sort_values(["endpoint_px", "mt_err_ms"], ascending=False).head(args.max_risk)
        chosen = ["raw", "k0", *inside.condition]
    print(f"risk stage: {chosen}", flush=True)
    labels = meta.user.to_numpy()
    risk = []
    passes = [("lda",), ("neural",)] if args.lda_first else [("neural", "lda")]
    remaining = sum((f, s, n) not in done for fs in passes for s in args.seeds for n in chosen for f in fs)
    print(f"risk runs to do: {remaining} (attacker, seed, condition)", flush=True)
    for families in passes:
        for seed in args.seeds:
            train_users = split_users(meta.user.unique(), TRAIN_FRACTION, seed)
            eval_users = set(meta.user.unique()) - train_users
            is_train = meta.user.isin(train_users).to_numpy()
            for name in chosen:
                todo = [f for f in families if (f, seed, name) not in done]
                if not todo:
                    continue
                started = time.time()
                spec = conditions[name]
                moves = spec if isinstance(spec, list) else tol_release(raw, sessions, *spec, seed=seed)
                if "neural" in todo:
                    x, length, ok = to_sequences(moves)
                    model = train(x[is_train & ok], length[is_train & ok], labels[is_train & ok], device, seed)
                    z = embed(model, x[ok], length[ok], device)
                    sub = meta.loc[meta.index[ok]].reset_index(drop=True)
                    tag = {"condition": name, "attacker": "neural", "seed": seed}
                    risk += [r | tag for r in privacy(z, sub, eval_users, seed)]
                if "lda" in todo:
                    feats, fok = standardized_features(moves, meta)
                    risk += evaluate(meta, fok, eval_users, {"lda": lambda g, f=feats: LdaScorer(f, g)}, seed,
                                     {"condition": name})
                pd.DataFrame(risk).to_csv(paths["risk"], index=False)
                print(f"  seed {seed} {name} {'+'.join(todo)}: done ({time.time() - started:.0f} s)", flush=True)
    if not risk:
        print("nothing left to run", flush=True)
        return
    frame = pd.DataFrame(risk)
    frame["attacker"] = frame.attacker.fillna("lda")
    table = frame.groupby(["condition", "attacker", "protocol"]).top1.mean().unstack(["attacker", "protocol"])
    print((100 * table).round(1).to_string())


if __name__ == "__main__":
    main()
