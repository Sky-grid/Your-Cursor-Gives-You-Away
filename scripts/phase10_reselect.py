"""Phase 10 replacement round (user request 2026-12-05: replace the two points dropped on the confirmation splits).

Fixed before any result was seen:
  1. Recompute the throughput tolerance (tp_rel_err; same formulas as tol_canon.py step 1 and --tp-check) on the
     release of every selection split 1-5 for the 74 sweep points that were within the tolerance on split 1.
     Split 1 must reproduce tol_canon_summary_sweep.csv exactly (checked; aborts otherwise).
  2. Candidates: points within 5% on all five selection releases. The two points already dropped by the tolerance
     recheck on splits 6-10 (tol_canon_tpcheck_confirm.csv) are excluded; only that tolerance outcome is used, not
     their risk on splits 6-10.
  3. Same selection rule as approved on 2026-12-05, from splits 1-5 only:
       main      = lowest five-split R (tol_canon_sweep_table.csv)
       session   = largest ss with se = sd = 0 (chosen from calibration only)
       movement  = largest sd with se = ss = 0 (chosen from calibration only)
  4. Points not yet measured on splits 6-10 are listed for confirmation (to_confirm); the runner passes them to
     tol_canon.py --risk-only --tp-check --seeds 6-10. One replacement round only: a point dropped again is reported.
Outputs (results/phase10/, refuses to overwrite): tol_canon_tpcheck_sweep.csv, tol_canon_reselect.csv.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
P10 = ROOT / "results" / "phase10"
OUT_TP = P10 / "tol_canon_tpcheck_sweep.csv"
OUT_SEL = P10 / "tol_canon_reselect.csv"
SEEDS = [1, 2, 3, 4, 5]


def main() -> None:
    for path in (OUT_TP, OUT_SEL):
        if path.exists():
            raise SystemExit(f"{path.name} exists; not overwriting")
    from lowpriority import lower  # noqa: PLC0415

    lower()
    from privacy_utility import throughput, windows  # noqa: PLC0415
    from tol_canon import TOLERANCE, name_of, tol_release  # noqa: PLC0415

    raw, meta = windows()
    meta = meta.reset_index(drop=True)
    meta["user"] = meta["user"].astype(str)
    sessions = meta.session.to_numpy()
    raw_tp = throughput(raw, meta)
    raw_end = np.array([[x[-1], y[-1]] for _t, x, y in raw])
    raw_mt = np.array([t[-1] - t[0] for t, _x, _y in raw])

    table = pd.read_csv(P10 / "tol_canon_sweep_table.csv")
    grid = table[table.condition.str.startswith("tol_")].reset_index(drop=True)
    rows, started = [], time.time()
    for i, r in grid.iterrows():
        spec = (float(r.se_px), float(r.sd), float(r.ss))
        if name_of(*spec) != r.condition:
            raise SystemExit(f"name mismatch: {name_of(*spec)} vs {r.condition}")
        for seed in SEEDS:
            moves = tol_release(raw, sessions, *spec, seed=seed)
            tp = throughput(moves, meta)
            common = raw_tp.index.intersection(tp.index)
            mt = np.array([t[-1] - t[0] for t, _x, _y in moves])
            end = np.array([[x[-1], y[-1]] for _t, x, y in moves])
            rows.append({"condition": r.condition, "seed": seed,
                         "tp_rel_err": float((np.abs(tp[common] - raw_tp[common]) / raw_tp[common]).median()),
                         "mt_err_ms": float(np.abs(mt - raw_mt).mean()),
                         "endpoint_px": float(np.linalg.norm(end - raw_end, axis=1).mean())})
        values = " ".join(f"{x['tp_rel_err']:.4f}" for x in rows[-len(SEEDS):])
        print(f"  {i + 1}/{len(grid)} {r.condition}: tp_rel_err {values} ({time.time() - started:.0f} s)", flush=True)
    tp = pd.DataFrame(rows)
    tp["within_tolerance"] = tp.tp_rel_err <= TOLERANCE

    split1 = tp[tp.seed == 1].set_index("condition").tp_rel_err
    diff = (split1 - grid.set_index("condition").tp_rel_err).abs().max()
    print(f"split 1 against tol_canon_summary_sweep.csv: max |diff| {diff:.2e}", flush=True)
    if not diff < 1e-12:
        raise SystemExit("split 1 does not reproduce the sweep calibration; stopping")
    tp.to_csv(OUT_TP, index=False)

    agg = tp.groupby("condition").agg(tp_max_s1_5=("tp_rel_err", "max"),
                                      splits_over_s1_5=("within_tolerance", lambda v: int((~v).sum())))
    grid = grid.merge(agg.reset_index(), on="condition")
    confirm_tp = pd.read_csv(P10 / "tol_canon_tpcheck_confirm.csv")
    dropped = set(confirm_tp.loc[~confirm_tp.within_tolerance, "condition"])
    measured = set(confirm_tp.condition)
    cand = grid[(grid.splits_over_s1_5 == 0) & ~grid.condition.isin(dropped)]
    print(f"candidates: {len(cand)} of {len(grid)} (within 5% on splits 1-5: {(grid.splits_over_s1_5 == 0).sum()}; "
          f"excluded as dropped on 6-10: {sorted(dropped)})", flush=True)

    picks = {"main": cand.loc[cand.R_within.idxmin()],
             "session": cand[(cand.se_px == 0) & (cand.sd == 0)].sort_values("ss").iloc[-1],
             "movement": cand[(cand.se_px == 0) & (cand.ss == 0)].sort_values("sd").iloc[-1]}
    sel = pd.DataFrame([{"role": role, "condition": p.condition, "selection_R_within": p.R_within,
                         "selection_R_within_hw": p.R_within_hw, "tp_rel_err_split1": p.tp_rel_err,
                         "tp_max_s1_5": p.tp_max_s1_5, "mt_err_ms": p.mt_err_ms, "preserved_split1": p.preserved,
                         "already_measured_6_10": p.condition in measured,
                         "to_confirm": p.condition not in measured} for role, p in picks.items()])
    sel.to_csv(OUT_SEL, index=False)
    print(sel.to_string(index=False), flush=True)
    print("to confirm: " + " ".join(dict.fromkeys(sel.loc[sel.to_confirm, "condition"])), flush=True)


if __name__ == "__main__":
    main()
