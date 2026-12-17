# Report index: chapters, tables and figures → scripts → result files

This index maps every chapter, table and figure of the course report (*Advanced Artificial Intelligence*, final report,
December 2026; 12 chapters and Appendix A) to the code that produced it and the aggregate result files that contain its
numbers. Nothing here requires raw data; no dataset is redistributed.

Path conventions
- No prefix: path relative to this repository's root.
- `r25/…`: the six-condition, four-model re-evaluation (report chapters 7, 8 and 12, Tables 6–8 and 11, Figure 4),
  copied into `r25/` with its code, documentation and aggregate tables. Per-probe score files, logs and the raw-data
  archive it reads are not included.

Some notes cite `PHASE*_REPORT.md`; these working notes are kept locally and are not part of the repository.

Status rules
- **verified**: the report's number (after rounding) appears in the named result file, or the named script writes the
  file and a summary that quotes the number names that file.
- **verified (numbers); figure script not found**: every plotted or quoted value was found in the named file, but no
  script here draws the figure as it appears in the report.
- **unverified**: see the note. "Recomputed" means the named file was re-aggregated and gave an exact match, but no
  file or script writes that number directly.

## 1. Index

The index has 39 rows:
- 21 verified;
- 4 verified (numbers) with no figure script found: Figures 2, 3 right, 4 and 5;
- 14 unverified.

| # | Report section | Key numbers | Script(s) | Result file(s) | Status |
|---|---|---|---|---|---|
| 1 | p. 2 summary table | 82.67 / 39.08 (166 candidates); Buffalo 12.3 / 10.8 (chance 0.68); 20.1 → 53.7; 84.4; 4.6 / 70.8; 21 conditions; 4 Hz 82.67 → 28.77; peak speed 38.4; AUC 0.72–0.76 | see rows 9–37 | see rows 9–37 | **unverified**: 38.4 cannot be traced (row 28). All other numbers are verified in the rows cited. |
| 2 | Ch. 1 text | 5 datasets, 721 users (414+119+21+19+148); split 248 / 166, 5 repeats | `r25/code/base.py` (split); `scripts/metric_attack.py` (`--seed 1…5`) | `r25/tables/model_ties.csv` (gallery_max 166), `r25/sensitivity_tables/matched_cells.csv` (candidates 166); `results/dataset_stats.csv` (user counts) | verified |
| 3 | Table 1: Findlater, SapiMouse, DFL, Bogazici | Findlater 414, 125.4 h, median 15.6 min, trial time 68.2 h; SapiMouse 119, 8.7 h, 243 sessions; DFL 21, 399 sessions, median ≈ 3.0 h (177.3 min); Bogazici 19, 1,921 h, median 8.9 h per day (536.1 min) | `scripts/dataset_stats.py` | `results/dataset_stats.csv` | verified. Note: `scripts/data_stats.py` → `results/data_stats/cursor_time.csv` uses a different session filter (Findlater 125.33 h, SapiMouse 242 sessions / 8.645 h, Bogazici 1,914.7 h). Use `dataset_stats.csv` as the source. Both the script and the CSV are untracked in git. |
| 4 | Table 1: Buffalo row | about 36 min per session (2 logs × about 18 min); cursor movement 1–3 min; 148 users, 3 sessions about 4 weeks apart | `scripts/dataset_stats.py` (docstring: Buffalo values are copied from the manuscript `content.js`) | none for the 36 min. `results/data_stats/cursor_time.csv` has a span median of 34.7 min and segment time 2.0 min (IQR 1.77–2.20). | **unverified**: the 36 min / 2 × 18 min values come from the manuscript, not from a result file. The "1–3 min" range is consistent with `cursor_time.csv` but is not stated there. |
| 5 | Table 1 note: trial counts | 91,568 trials; 84,752 movements before model filters | `scripts/data_stats.py`; `r25/code/base.py` | `results/data_stats/findlater_drops.csv` (All, trials 91,568); `r25/sensitivity_tables/common_eligibility.csv` (source 84,752); `r25/audit/clock_inputs.csv` (source_windows 84,752) | verified |
| 6 | Table 1: DFL span; note on speed analysis | DFL up to 206 days; 84,950 successful trials (Ch. 9 sample) | — | 206: only `PHASE0_REPORT.md` (text, no file named). 84,950: only `r25/R25_protocol_KO.md` (text). | **unverified**: no result file holds either number. |
| 7 | Figure 1 (pipeline schematic) | 248 per split, 166 evaluation users | not found (`paper/make_paper_figures.py` `overview()` draws a different schematic, `fig_overview.png`) | — | **unverified**: schematic. The script that drew this figure was not found. |
| 8 | Table 2 and Ch. 2 encoder settings | 33 LDA features; FCN 128 pairs of abs(dx), abs(dy); encoder 6 channels, ≤ 96 steps, 128-d, CosFace, AdamW, 25 epochs, batch 512, lr 0.001 | `scripts/metric_attack.py` (EPOCHS=25, BATCH=512, LR=1e-3, EMBED=128, AdamW + OneCycleLR); `scripts/sequences.py` (MAX_STEPS=96); `scripts/prior_attackers.py` (FCN, CCS SVM); `r25/code/classic.py` (33-column feature matrix) | — (code constants) | verified (code constants) |
| 9 | Ch. 3: raw linkage | Findlater within 82.9, cross 38.7; SapiMouse 79.0 with 48 candidates | `scripts/metric_attack.py` (via `scripts/run_splits.sh`), `scripts/linkage_free.py` | `results/phase1/metric_attack_split{1..5}.csv` (k = 25, neural: 82.91 / 38.72 / 79.01; enrolled 48), quoted in `PHASE1_REPORT.md` | verified |
| 10 | Ch. 3: Buffalo data | 859 files; 48,298 segments; probes of 25 consecutive segments | `scripts/buffalo.py`; `scripts/data_stats.py` | `results/data_stats/cursor_time.csv` (segments_used total 48,298), `results/data_stats/segment_counts.csv` | **unverified**: 48,298 is verified. 859 is not in any file (`buffalo_logs.csv` lists 888 log parts). |
| 11 | Figure 2 and text | DFL FCN > 14 d 53.1; Bogazici encoder > 14 d 51.9; Buffalo encoder 4 wk 12.3, 8 wk 10.8, two-session enrolment 16.1; chance 0.68 | `scripts/prior_attackers.py`, `scripts/metric_attack.py` (DFL); `scripts/bogazici.py`; `scripts/buffalo.py` | `results/phase1/prior_attackers_split*.csv` (FCN > 14 d 53.1; CCS multiclass 34.8 / 38.5 / 32.5 / 37.3); `results/phase1/metric_attack_split*.csv` (DFL LDA, neural); `results/phase4/bogazici_seed*.csv` (enrol1 > 14 d neural 51.9); `results/phase7/buffalo_raw_seed*.csv` (12.29 / 10.76 / 16.11; chance 0.00676) | **verified (numbers); figure script not found**. `paper/make_paper_figures.py` `longterm()` draws a different version (`fig_longterm.png`: no DFL CCS/FCN, bar style). |
| 12 | Ch. 3: candidate count | Buffalo 10 → 148 candidates: 41.1 → 12.2 | `scripts/buffalo_scaling.py` | `results/phase7/buffalo_scaling_seed*.csv` (neural, k = 25, s1→s2: 41.06 → 12.16); `PHASE7_REPORT.md` J4 | verified |
| 13 | Ch. 3: device | about 33 same-device users: mouse 88.8, touchpad 90.6 | `scripts/device_split.py` (`scripts/run_device_a1.sh`) | `results/phase4/device_a1_seed*.csv` (homogeneous, neural, within); `PHASE4_REPORT.md` | verified |
| 14 | Table 3 | static / adaptive: gauss16 20.1 / 53.7; jitter40 45.9 / 65.6; smooth400 54.2 / 71.3; min-jerk, original times 14.8 / 59.2; 4 Hz 24.8 / 28.8; min-jerk 60 Hz 5.0 / 5.0 | `scripts/privacy_utility.py` (`scripts/run_phase2_seeds.sh`), `scripts/anonymize.py` | `results/phase2/privacy_utility_seed{1..5}_full.csv`; `PHASE2_REPORT.md` | verified |
| 15 | Ch. 4: blended path inversion | one split: static 50.3 → after inversion 84.4; adaptive over 5 splits 78.0 | `scripts/inversion_check.py`; `scripts/privacy_utility.py` | `results/phase2/inversion_check_seed1.csv` (α = 0.75 anonymized 0.5026, inverted 0.8436); `privacy_utility_seed*_full.csv` (canonical 0.75 adaptive 78.0) | verified |
| 16 | Table 4 | Findlater, 25 ep: 82.7 ± 1.9 / 39.1 ± 3.8 / 18.4 ± 2.4; pooled, 25 ep: 84.6 ± 1.8 / 43.0 ± 1.4 / 20.2 ± 2.8; pooled, 50 ep: 85.0 ± 1.5 / 51.0 ± 1.7 / 17.8 ± 3.8; 59 held-out Buffalo users | `scripts/multi_train.py` (summary `scripts/summarize_phase7.py`) | `results/phase7/multi_seed{1..5}.csv` (Buffalo: group = all, s1→s3); quoted in `PHASE7_REPORT.md` lines 70–71 | verified. Do not use `results/review/multi_fx2_summary.csv`: its Buffalo values differ (18.20 ± 2.32, 20.07 ± 2.85). |
| 17 | Ch. 5 text | sequences about 51k → 97k; updates 2,475–2,500 → 4,725–4,775; cross-task gain per split 6.7–9.0 | `scripts/multi_train.py` | `results/phase7/multi_seed*.csv` (train_n 50,453–51,114 and 96,339–97,494) | **unverified (recomputed)**: train_n is in the file. The update counts are arithmetic (ceil(train_n / 512) × epochs). The per-split gains (6.69–9.01) were recomputed and are not stored in any file. |
| 18 | Figure 3 right and Ch. 6 text | within: 3.7, 4.6, 26.4, 70.8; cross: 1.3, 1.9, 5.6, 25.4 | FCN runs: `scripts/adaptive_strong.py` (base and `pauses` tags); empty-probe adjustment re-derived and asserted by `r25/code/summarize.py` `archived()` | `r25/audit/clock_sensitivity.csv` (top1 for uniform/original; `empty_adjusted` for count/long_gaps); unadjusted values in `results/review/timing_decomposition.csv` (top1_fcn 3.66 / 4.78 / 26.59 / 70.76) and `results/phase2/adaptive_strong_pauses_seed*.csv` | **verified (numbers); figure script not found**. The script that wrote `r25/audit/clock_sensitivity.csv` is not in the inputs (Mac-side audit input). |
| 19 | Figure 3 left (example) | 780 ms movement; 48 points at 60 Hz; 23 original points; 150 / 250 ms gaps | not found | — | **unverified**: single-movement illustration. No script or file was found. |
| 20 | Ch. 6: conditional interpolation rule | median interval > about 17.67 ms (1000/60 + 1) → 60 Hz | `r25/code/base.py` line 216; `r25/code/lengths.py` (three policies) | — (code constant) | verified (code constant) |
| 21 | Table 5 and note | +67.20 [64.36, 69.86]; +67.16 [64.31, 69.84]; 5.18 pp; 7 inputs × 5 splits | would be `r25/run_r25.py --plan full` → `r25/code/summarize.py` (writes `fig3c.csv`) | not present: `r25/run_manifest.json` says `"plan": "core"`, and `r25/tables/` has no `fig3c.csv` or `fig3_inputs.csv` | **unverified**: cannot be traced in the inputs. |
| 22 | Table 6 | per-model within Top-1: encoder 82.67 / 28.77 / 9.00 / 5.06 / 31.57 / 58.94; FCN 77.74 / 11.45 / 2.25 / 3.80 / 15.35 / 71.18; LDA 49.70 / 25.50 / 13.04 / 9.82 / 25.76 / 18.99; SVM 10.24 / 4.11 / 2.92 / 1.44 / 2.84 / 4.18 | `r25/run_r25.py` → `r25/code/{base,classic,deep,score,summarize}.py` | `r25/tables/model_ties.csv` (column `fractional`); also `r25/sensitivity_tables/sensitivity_models.csv` (base / legacy) | verified |
| 23 | Table 7, Ch. 7 text, Ch. 6 interpretation | max-model R25 with participant CIs (12 values, e.g. 82.67 [80.54, 84.78], 71.18 [68.37, 73.82], 25.19 [22.47, 27.98]); LDA − FCN at K=0 uniform 6.02; original − uniform: FCN +67.38, max +61.36; 9.82 → 71.18 | `r25/code/summarize.py`; `r25/validation/report.py` (contrasts) | `r25/tables/R25.csv` (rule = fractional); `r25/sensitivity_tables/defense_contrasts.csv` (original − uniform, within); `r25/REPORT_KO.md` §1 | verified |
| 24 | Table 8 and Ch. 8 text | per task, 4 Hz / K=2: Pointing 26.63 / 37.59 (−10.97), Crossing 24.33 / 29.78 (−5.45), Dragging 37.15 / 33.61 (+3.53), Steering 27.00 / 25.28 (+1.72); mean without Pointing −0.07; encoder highest in all tasks | `r25/code/summarize.py` (writes the cells only) | `r25/tables/score_cells.csv` | **unverified (recomputed)**: the mean of `fractional` by run × model × task over 15 cells reproduces every value exactly. No script writes this per-task table. |
| 25 | Figure 4 and Ch. 8 text | within 4 Hz − K=2 −2.79 [−4.80, −0.82]; cross +1.37 [0.23, 2.47]; +1.24; +0.25 [−0.52, 1.09] / [−0.53, 1.09]; +1.36; +1.79; LDA highest cross for both defenses; encoder highest under gallery/development-source scaling | `r25/run_all.py` → `r25/validation/analysis.py`, `r25/validation/report.py` | `r25/sensitivity_tables/defense_contrasts.csv`, `sensitivity_R25.csv` (winner), `sensitivity_models.csv`; `r25/REPORT_KO.md` §4 | **verified (numbers); figure script not found** |
| 26 | Ch. 9 text | mean rank correlation of pointing measures: 4 Hz 0.75, K=2 0.65; median speed-profile r: 0.71, 0.75 | `scripts/fidelity.py`; `scripts/review_tables.py final` | `results/review/scorecard_final_v2.csv` (mk_rho 0.753 / 0.653; speed_r 0.706 / 0.753); same values in `r25/audit/scorecard.csv` and `results/phase8/fidelity.csv` / `scorecard.csv` | verified |
| 27 | Figure 5 (21 conditions) | x = exploratory within Top-1 (e.g. raw 82.50, 4 Hz 28.79, K=2 31.20, noise 53.67); (a) shape_dev, (b) speed_r, (c) mk_rho, (d) preserved (4 Hz 40/43 = 0.930); error bars from R_hw | not found (producer of `r25/audit/scorecard.csv` and the plotting script). `r25/code/summarize.py` reads the CSV and reconstructs `r25/reference/archive_21.csv`. | `r25/audit/scorecard.csv` (21 rows); `r25/reference/archive_21.csv` | **verified (numbers); figure script not found**. The x values differ from `results/review/scorecard_final_v2/v3.csv` (e.g. 4 Hz 30.49), so that file is not the source. |
| 28 | Ch. 9 text and Figure 6 right | 84,950 trials; samples 53 → 5; path length 98.3%; peak speed 38.4% [26.8, 50.7]; 8 Hz 51.2 [36.2, 64.0]; 2 Hz 27.1 [18.3, 39.1] | not found | none found in `results/`, `PHASE*_REPORT.md` or `r25/` | **unverified**: cannot be traced. |
| 29 | Ch. 10 and Figure 6 left | 33 outcomes, 66 coefficients; 43 significant; 40 kept, 2 lost, 1 sign flip; 5 of 23 newly significant; 46 in total | `scripts/accessibility_utility.py` (study effects); `scripts/conclusion_fidelity.py` | `results/phase8/conclusion_effects.csv`, `results/phase8/conclusions.csv` (down4 preserved 0.930, lost 0.047, reversed 0.023), `results/review/conclusions_multcomp.csv` (66 / 43 / 40 / 2 / 1) | verified (40/43 and 5/23 also recomputed from `conclusion_effects.csv`) |
| 30 | Table 9 | p raw / 4 Hz: 0.072 / 0.003; 0.294 / 0.025; 0.410 / < 0.001; 0.108 / < 0.001; 0.514 / 0.036 | `scripts/conclusion_fidelity.py` | `results/phase8/conclusion_effects.csv` (raw vs down4 rows) | verified |
| 31 | Table 9 note (Holm / BH) | both corrections: Dragging end-speed SD and Pointing peak speed remain newly significant | `scripts/review_tables.py` (multcomp) | `results/review/conclusions_multcomp.csv` (counts only) | **unverified (recomputed)**: applying Holm and BH within each condition's 66 p values from `conclusion_effects.csv` gives the same two relations. No file lists them. |
| 32 | Ch. 10 effect-size example | 412 users; age → Pointing peak speed −0.215 → −0.049 per 10 years (raw SD units) | `scripts/conclusion_fidelity.py` | `results/phase8/conclusion_effects.csv` (raw beta −0.2154, n = 412; down4 beta −0.160 in its own units) | **unverified**: 412 and −0.215 are verified. −0.049 (rescaled to raw SD) is not in any file. |
| 33 | Ch. 10 sensitivity | without the 8 timing (t_peak) coefficients: 39 of 40 kept, 4 of 18 new; reconstruction of 64 coefficients: 61 agree, 3 differ (all t_peak) | — | `results/phase8/conclusion_effects.csv` (39 / 40 and 4 / 18 recomputed) | **unverified**: 39/40 and 4/18 were recomputed (exact). The 64 / 61 / 3 reconstruction is not in any file. |
| 34 | Table 10 and Ch. 11 text | AUC: raw 0.769, 4 Hz 0.751, 500 ms rounding 0.760, session normalization 0.760, + 4 Hz 0.723; duration-only 0.745 → 0.570; time error 249 / 294 ms; retained 93.0 / 93.0 / 60.5 / 51.2% | `scripts/accessibility_utility.py`, `scripts/privacy_utility.py` (attr), `scripts/attr_session_norm.py` | `results/phase5/detection.csv`, `detection_attr.csv`, `study_summary_attr.csv`; `results/phase2/privacy_utility_seed*_attr.csv` (mt_err 248.6 ms); `results/phase7/session_norm_{detection,summary,utility}.csv`; `PHASE7_REPORT.md` J5/J7 | verified |
| 35 | Ch. 11 activity classification | balanced accuracy 21.5% (motor), 24.2% (position); chance 20% | `scripts/realuse_utility.py` (writes `results/phase7/realuse_utility.csv`) | file **missing** from `results/phase7/`. Only `PHASE7_REPORT.md` line 178 quotes 0.215 / 0.242. | **unverified**: the result file is absent. |
| 36 | Ch. 12 bootstrap design | 638,334 scored probes (with repeats); 379 unique participants; 5,000 resamples; 60 cells | `r25/code/summarize.py`; `r25/validation/report.py` | `r25/tables/model_ties.csv` (sum of probes = 638,334; n_people 379); `r25/validation_manifest.json` (5,000, seed 20261215); `r25/sensitivity_tables/checks.txt` | verified |
| 37 | Table 11 | within raw − 4 Hz +53.90 [51.36, 56.50]; cross raw − 4 Hz +32.02 [28.96, 34.88]; within 4 Hz − K=2 −2.79 [−4.80, −0.82] | `r25/validation/report.py` | `r25/sensitivity_tables/defense_contrasts.csv` (model = R25, variant = legacy) | verified |
| 38 | Ch. 12 reproduction scope | 12 estimates (Table 7) and the paired contrasts (Table 11, Figure 4) re-checked against the manuscript | `r25/code/verify.py`, `r25/validation/report.py` | `r25/tables/R25.csv` (12 fractional estimates) | verified (estimates in `r25/tables/R25.csv`; contrasts in `r25/sensitivity_tables/defense_contrasts.csv`, rows 25 and 37) |

| 39 | Appendix Table A1 (21 conditions) | within / across Top-1 of the exploration stage, e.g. raw 82.5 / 38.8, 4 Hz 28.8 / 7.1, K=2 31.2 / 5.7, K=0 9.8 / 3.4 | not found (Mac-side producer of `r25/audit/scorecard.csv`) | `r25/audit/scorecard.csv` (`R_within`, `R_cross`) | verified (numbers) |

## 2. Scripts needed to reproduce report results but not listed in the table

Main repository:
- Data download and preparation:
  - `scripts/download_data.py`
  - `scripts/ingest_findlater.py`
  - `scripts/features.py` (also the LDA attacker), `scripts/linkage_baseline.py`
  - `scripts/free_features.py`
  - `scripts/sequences.py` (cached sequences)
  - `scripts/bogazici.py` and `scripts/buffalo.py` as loaders
- Shared modules:
  - `scripts/anonymize.py` (every transform)
  - `scripts/lowpriority.py`
- Run queues with the exact seeds and options:
  - `scripts/run_splits.sh`
  - `scripts/run_phase2_seeds.sh`
  - `scripts/run_device_a1.sh`
  - `scripts/run_adaptive_strong.sh`
  - `scripts/run_priority3.sh`
  - `scripts/run_overnight*.sh` (phase 7 jobs J1–J7)
  - `scripts/run_review_queue*.sh`
- Summaries:
  - `scripts/summarize_phase7.py` (Table 4 and Buffalo tables as printed in `PHASE7_REPORT.md`)
  - `scripts/review_tables.py` (`timing_decomposition.csv`, scorecards, multcomp)
  - `scripts/summarize_attacker_max.py`
  - `scripts/adaptive_lda_ccs.py` (the LDA/CCS columns of the scorecard behind rows 26–27)

R25:
- Entry points:
  - `r25/run_r25.py` (stage 1)
  - `r25/run_all.py` (stages 1–3)
  - `r25/START_HERE.cmd`, `r25/desktop_menu.py` (menu wrapper)
- Code:
  - `r25/code/base.py`, `classic.py`, `deep.py`, `score.py`, `lengths.py`, `verify.py`
  - `r25/audit/anonymize.py`, `r25/audit/features.py` (copies used by `base.py`)
- Checks and environment: `r25/selftest.py`, `r25/test_extra.py`, `r25/requirements.txt`
- Not in this repository:
  - the scripts that produced `r25/audit/{scorecard,clock_sensitivity,clock_cells,clock_inputs,timing}.csv` and `r25/reference/archive_21.csv` (Mac-side);
  - the drawing scripts for report Figures 1–6.

## 3. Report numbers that could not be traced at all

- Ch. 3: 859 Buffalo files (`buffalo_logs.csv` has 888 log parts).
- Table 1:
  - Buffalo "about 36 min per session (2 logs × about 18 min)": manuscript only.
  - DFL "up to 206 days": `PHASE0_REPORT.md` text only.
- Table 1 note / Ch. 9: 84,950 successful trials. Only the R25 protocol text has it; no result file.
- Figure 3 left: 780 ms example; 48 and 23 points; 150 / 250 ms gaps.
- Table 5:
  - +67.20 [64.36, 69.86] and +67.16 [64.31, 69.84];
  - the note's 5.18 pp;
  - "7 inputs". The R25 full-plan outputs are absent; the run was `core`.
- Ch. 9 and Figure 6 right:
  - samples 53 → 5;
  - path length 98.3%;
  - peak speed 38.4% [26.8, 50.7], 8 Hz 51.2 [36.2, 64.0], 2 Hz 27.1 [18.3, 39.1].
  - 38.4% is also on p. 2.
- Ch. 10:
  - −0.049 (rescaled age coefficient);
  - the 64-coefficient reconstruction (61 agree, 3 differ).
- Ch. 11: activity balanced accuracy 21.5 / 24.2. Quoted in `PHASE7_REPORT.md`, but `results/phase7/realuse_utility.csv` is missing.
