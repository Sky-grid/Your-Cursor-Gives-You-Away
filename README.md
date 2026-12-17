# Your Cursor Gives You Away

Code and result files for the paper *"Your Cursor Gives You Away: Measuring Re-identification Risk in Mouse Movement
Data and Testing Defenses Against Adaptive Attackers"* (manuscript in preparation).

The code measures how well pseudonymous mouse-cursor logs can be linked to the people who produced them. It then
evaluates trajectory anonymizers against attackers that know the defense and re-train on its output.

- **Threat model.** One-to-many linkage. A recipient holds a few labelled movements per known person (gallery) and
  links a new pseudonymous session of k = 25 movements (probe).
- **Attackers.** Four families:
  - hand-crafted features with shrinkage LDA;
  - the angle-based SVM of Zheng et al. (CCS 2011);
  - the SapiMouse FCN (Antal et al., SACI 2021);
  - a neural CNN + BiGRU encoder trained with a CosFace loss.

  Static attackers are trained on raw data; adaptive attackers are re-trained on anonymized data.
- **Defenses** (`scripts/anonymize.py`): Gaussian noise, time jitter, smoothing, a uniform clock, downsampling, and
  motor canonicalization. Canonicalization replaces each movement with a minimum-jerk path that keeps K sine terms of
  the deviation; combinations are also included.
- **Evaluation.**
  - Protection: residual risk R is the maximum adaptive Top-1 over attacker families, plus the lowest EER.
  - Preservation, at three levels:
    - trajectories: path and shape deviation, speed-profile correlation;
    - pointing measures: kinematics and the MacKenzie path measures;
    - study conclusions: effects of motor impairment and age in an accessibility study.
- **Data.** Five public or shareable datasets with 721 users in total (see below).

## Repository layout

| Path | Contents |
|---|---|
| `scripts/` | Every experiment. Each script starts with a docstring that states its inputs, outputs and usage. |
| `scripts/download_data.py` | Downloads the public datasets from their original sources. |
| `results/phase0` … `results/phase9` | Aggregate result tables (CSV) behind the paper's tables and figures. |
| `results/data_stats`, `results/fcn_check` | Dataset statistics, and the check of our SapiMouse FCN port against the official code. |
| `paper/make_paper_figures.py` | Draws the paper figures from `results/` (no raw data needed). |
| `r25/` | Six-condition, four-model re-evaluation with participant-level paired bootstrap: code, methods (`METHODS_KO.md`, `R25_Methods_EN.md`) and aggregate tables. |
| `REPORT_INDEX.md` | Maps each chapter, table and figure of the course report to its scripts and result files, with a verification status. |
| `data/`, `cache/` | Created locally: raw data and parsed caches. They are not part of the repository. |

Per-probe predictions, run logs and per-user outputs derived from the Buffalo data are not included.

## Setup

Requirements:
- Python 3.12, managed with [uv](https://docs.astral.sh/uv/).
- A CUDA GPU for the neural attackers. The experiments were run on Windows 11 with one 8 GB GPU. PyTorch is installed
  from the CUDA 12.8 wheel index declared in `pyproject.toml`.

```bash
uv sync --extra gpu        # creates .venv from uv.lock (drop --extra gpu for CPU-only analyses)
```

Run scripts from the repository root with `uv run python -I -W ignore scripts/<name>.py`.

Experiment scripts lower their own process priority and cap CPU threads (`scripts/lowpriority.py`). Set
`MOUSE_FULL_SPEED=1` to disable this.

## Data

No dataset is redistributed here. The four public datasets are downloaded from their original sources:

```bash
uv run python -I scripts/download_data.py all                    # or: findlater sapimouse dfl bogazici
uv run python -I scripts/download_data.py bogazici --training-only   # Bogazici: extract only what the scripts use
```

| Dataset | Users | Source | License | Download | Unpacked to |
|---|---|---|---|---|---|
| Findlater & Zhang, ASSETS 2020 | 414 (desktop) | [github.com/leahkf/mouseandtouchinput](https://github.com/leahkf/mouseandtouchinput) | CC BY 4.0 | GitHub archive | `data/findlater/` |
| SapiMouse, Antal et al., SACI 2021 | 120 | [ms.sapientia.ro/~manyi/sapimouse](https://www.ms.sapientia.ro/~manyi/sapimouse/sapimouse.html) | see source | 8 MB | `data/sapimouse/sapimouse/` |
| DFL, Antal & Dénes-Fazakas, SACI 2019 | 21 | [ms.sapientia.ro/~manyi/DFL.html](https://ms.sapientia.ro/~manyi/DFL.html) | see source | 21 zip files | `data/dfl/extracted/` |
| Bogazici (BOUN), Kılıç et al., Data in Brief 2021 | 19 (training part) | [Mendeley Data, doi:10.17632/w6cxr8yc7p.2](https://data.mendeley.com/datasets/w6cxr8yc7p/2) | CC BY 4.0 | 4.9 GB, split zip | `data/bogazici/extracted/` |
| Buffalo (UB) mouse-and-events, Sun et al., WIFS 2016 | 148 | University at Buffalo, on request | release agreement | not public | `data/buffalo/` or `$BUFFALO_DIR` |

- The downloader checks file sizes, and the Mendeley SHA-256 hashes for Bogazici.
- It unpacks the Bogazici split zip in pure Python, so no 7-Zip is needed.
- It skips files that are already present.
- One SapiMouse user (user77) is left out by the loader, because that user's file names carry no recording date.
  The analyses therefore use 119 SapiMouse users.

**Buffalo.** The Buffalo dataset is available from the University at Buffalo on request, under a dataset release
agreement. Put its `*.txt` log files in `data/buffalo/`, or point the environment variable `BUFFALO_DIR` to their
folder.

The logs also contain computer names, user names, IP addresses and window titles. The code reads only cursor
coordinates, clicks and timestamps (`buffalo.read_log`). Its outputs are aggregates over users.

## Reproducing the results

Most experiments use five random user splits (`--seed 1` … `--seed 5`; 60% of users train the attackers, 40% are
held out). The `scripts/run_*.sh` files are the exact queues used for the paper, with their seeds and options.

1. **Prepare the data** (parsed caches go to `cache/`):
   ```bash
   uv run python -I scripts/ingest_findlater.py                 # Findlater logs -> trials and events tables
   uv run python -I scripts/features.py --resample-hz 60        # hand-crafted features on a 60 Hz grid
   uv run python -I scripts/free_features.py sapimouse          # free-use segments and features (also: dfl)
   uv run python -I scripts/sequences.py findlater              # sequences for the neural attacker (also: sapimouse, dfl)
   ```
   Bogazici and Buffalo segments are cached on first use by `bogazici.py` and `buffalo.py`.
2. **Re-identification risk on raw data:**
   - `linkage_baseline.py`: LDA.
   - `metric_attack.py`: the neural encoder; repeated over splits by `run_splits.sh`.
   - `prior_attackers.py`: CCS 2011 SVM and SapiMouse FCN.
   - `linkage_free.py`: SapiMouse and DFL.
   - `bogazici.py`, `buffalo.py`, `buffalo_scaling.py`: long-term linkage.
   - `device_split.py`: linkage by pointing device.
   - `multi_train.py`: encoders trained on several datasets.
3. **Defenses against adaptive attackers:**
   - `privacy_utility.py`: all anonymizers, static and adaptive neural attacker; see `run_phase2_seeds.sh`.
   - `adaptive_strong.py`: stronger neural and FCN attackers.
   - `adaptive_lda_ccs.py`: adaptive LDA and CCS.
   - `summarize_attacker_max.py`: maximum over families.
   - `inversion_check.py`: invertibility of partial canonicalization.
   - `privacy_free.py`, `sapimouse_lda.py`: SapiMouse.
   - `bogazici_defenses.py`, `buffalo.py --defenses …`: long-term datasets.
4. **Preservation:**
   - `fidelity.py`: trajectories and MacKenzie measures.
   - `fidelity_multi.py`: other datasets.
   - `accessibility_utility.py`: study effects and motor-impairment detection.
   - `conclusion_fidelity.py`: confidence-interval overlap of study effects.
   - `realuse_utility.py`, `attr_session_norm.py`: real-use utility and attribute defenses.
5. **Scorecards and figures:**
   ```bash
   uv run python -I scripts/scorecard.py               # results/phase8/scorecard.csv, targets.csv
   uv run python -I scripts/review_tables.py final     # results/review/scorecard_final_v2.csv, targets_final_v2.csv
   uv run python -I scripts/scorecard_longterm.py      # results/phase9/scorecard_{buffalo,bogazici}.csv
   uv run python -I paper/make_paper_figures.py        # paper/figures/*.png from results/
   ```
   `scorecard_final_v2.csv` is the Findlater scorecard used in the manuscript. It adds three things to `scorecard.csv`:
   - the strong attack set on every position defense (including EER);
   - the four canonicalization + downsampling combinations;
   - a kinematic correlation counted as 0 when a measure becomes constant.
6. **Checks:**
   - `fcn_check.py`: our FCN port against the official SapiMouse protocol. It needs the official repository unpacked
     in `external/sapimouse_official/extracted/sapimouse-main`.
   - `anomaly_checks.py`: cause analyses.
   - `data_stats.py`: dataset statistics.
   - `review_tables.py`, `review_lda.py`, `bogazici_review.py`, `device_errors.py`: robustness checks.

Each script prints its main table and writes a CSV to `results/<phase>/`. The CSVs in this repository are the ones
behind the manuscript, so tables and figures can be regenerated without the raw data.

## License

- **Code:** MIT, see `LICENSE`.
- **Datasets:** each dataset keeps its own license or agreement (table above).
- **SapiMouse FCN:** `scripts/prior_attackers.py` re-implements the architecture of the official SapiMouse code
  (Apache-2.0) in PyTorch; no code from that repository is included.

## Citation

The citation will be added when the paper is published.
