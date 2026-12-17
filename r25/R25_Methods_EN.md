# Manuscript draft | Fixed-budget linkage on Findlater

**Editorial note.** Use the passages below only for conditions that finish all five splits for all four models. The proposed re-evaluation treats fractional credit as its primary analysis. Keep the historical ranking convention explicit wherever the original estimates remain. Replace the bracketed fields with values from a single verified run. The current draft contains no new performance estimates.

## Methods

### Source windows and participant allocation

We used the desktop records of 414 participants in Findlater and Zhang’s *Input Accessibility* dataset. For each participant and task, we retained the attempt with the most recorded blocks, resolving equal counts in favor of the larger numeric task ID. This left 91,568 trials. We extracted mouse movements from the first start-area activation, or the first movement if activation was missing, through the final button press for pointing, the final button release for dragging and steering, or trial end for crossing and missing button events. We required at least five in-window mousemove events before collapsing duplicate timestamps. We retained the first coordinate at each timestamp. These steps yielded 84,752 movement windows before model-specific filtering. This linkage sample was constructed separately from the successful-trial utility sample.

We permuted lexicographically sorted participant identifiers with NumPy’s default random generator using seeds 1 through 5. Each split allocated 248 participants to model development and 166 to the evaluation pool. These groups were disjoint within each split. Participants could recur across splits. Each release transformation was applied consistently to development, enrollment, and probe data.

### Closed-set linkage

We scored each probe independently against every enrolled pseudonymous candidate. The true author of each eligible probe was enrolled. For within-task linkage, enrollment required at least five usable movements in block 0 of the task. Enrolled participants with at least five usable movements in block 1 contributed one probe window per draw. We retained eligible candidates even when they supplied no probe.

For cross-task linkage, enrollment required at least five usable movements pooled across both blocks of the other three tasks. The target task was withheld from enrollment for the evaluation participants. The FCN pooled the two target-task blocks before applying the five-movement threshold and sampling a probe. The base neural encoder, LDA, and CCS implementation treated each target-task block as a separate probe window, applying eligibility and sampling independently to each block. Consequently, cross-task models shared a per-probe budget but could differ in the number and composition of probes.

We made three draws per eligible window, sampling 25 movements without replacement when more than 25 were available and retaining all movements otherwise. Draws could overlap. Movements need not have been consecutive. The evaluation pool, enrolled gallery, and set of authors contributing probes were distinguished throughout.

### Candidate scoring

The base neural encoder and FCN learned representations on development participants. We averaged unit-normalized embeddings over movements for the encoder and over complete blocks of 128 coordinate differences for the FCN. We normalized the resulting enrollment and probe vectors and scored candidates by cosine similarity. For the FCN, we computed absolute coordinate differences within each movement before concatenation. Enrollment blocks never crossed source sessions. We discarded incomplete tails and assigned identical scores to all candidates when a probe contained no complete block.

The shrinkage LDA used 33 trajectory features, excluding click features even for the raw reference. We retained the original implementation’s task-wise standardization over all complete observations in each release before splitting. This preprocessing used unlabeled evaluation-distribution information. LDA was fitted to the enrolled classes and averaged candidate log posterior probabilities across probe movements. The CCS-based classifier used the same enrollment and probe eligibility filter and computed 26 features per group of five movements. We selected RBF SVM hyperparameters on development participants, fitted a multiclass SVM on enrollment groups, and averaged candidate decision scores across complete probe groups.

### Top-1 credit and fixed-budget risk

For a probe with m candidates tied at the exact maximum score, we assigned fractional credit of 1/m if the true author was among them and zero otherwise. This equals expected Top-1 accuracy under uniform tie breaking. We also reported the historical optimistic rule, which gives full credit whenever the true author attains the maximum, and a strict rule requiring a unique correct maximum. A probe with no complete FCN block received fractional credit of 1/G for a gallery of G candidates. We applied this rule once.

For each release, linkage protocol, and scoring rule, we averaged probe credit within each split–task–draw cell. Each model’s Top-1 estimate was the equally weighted mean of the 60 cell means (five splits, four tasks, three draws). We defined R₂₅ as the largest of the four model means. The subscript denotes the maximum number of movements per probe. Model selection took place after averaging across cells.

### Uncertainty

We drew 5,000 paired participant bootstrap samples from the 379 distinct participants who appeared in at least one evaluation pool, using seed 20261215. Each sample contained 379 draws with replacement. We applied each participant’s multiplicity to all their probe observations across splits, tasks, blocks, draws, releases, models, and scoring rules. We recomputed weighted cell means and selected the largest model mean separately in each replicate. We used the 2.5th and 97.5th percentiles of replicate estimates or within-replicate contrasts. These intervals describe variation in probe authors conditional on fitted models, fixed galleries, and sampled probes.

Where retained for comparison, descriptive half-widths equal the 0.975 quantile of Student’s t distribution with four degrees of freedom times the sample standard deviation of the selected model’s five split means divided by √5. Repeated splits share participants. We report these half-widths separately from participant bootstrap intervals.

## Optional text for the full-plan FCN analysis

We held the minimum-jerk path function fixed and varied the sampling schedule across a uniform 60 Hz grid, evenly spaced events preserving the original count, events additionally preserving gaps longer than 50 ms, and the original event timestamps. We compared three FCN input policies. The legacy policy applied conditional interpolation except in the two re-spaced event conditions. The other policies disabled additional interpolation throughout or applied the same conditional rule throughout. The rule interpolated a movement at 60 Hz when its median inter-event interval exceeded 1000/60 + 1 ms. We used the legacy FCN in the four-model comparison and reported the additional policies separately. The historical figure adjusted only probes without complete blocks. The re-evaluation applied the specified tie rule to every probe.

## Reporting templates

**Results.** Under [release] in the [within-task / cross-task] protocol, [model] achieved the highest mean fractional Top-1 accuracy. R₂₅ was [value]% (95% participant bootstrap interval [lower, upper]%). With the same fitted models and sampled probes, optimistic scoring increased R₂₅ by [difference] percentage points (95% paired interval [lower, upper] percentage points).

**Contrast.** The difference in fractional R₂₅ between [release A] and [release B], computed as A minus B, was [difference] percentage points (95% paired participant bootstrap interval [lower, upper] percentage points).

**Table note.** Each model column reports mean Top-1 accuracy (%) across 60 equally weighted cells. R₂₅ is the largest model mean for the indicated protocol. Brackets give 95% participant bootstrap intervals with model reselection in each replicate. [If retained, ± gives the descriptive split half-width for the selected model.]

## Author checks before insertion

- Filter `R25.csv` by `protocol`, `run`, and `rule=fractional`. Use `winner`, `R25`, `participant_lo95`, and `participant_hi95`. Use `model_ties.csv` for individual models.
- Read contrasts from `paired_5000.csv` with `model=R25`. Match the direction and units in `comparison`. For tie effects use `[run]:optimistic-fractional`. `delta_vs_paper_pp` also reflects retraining and reconstruction differences.
- Label the six matching releases as a subset of the historical 21-condition comparison. The two re-spaced event controls are additional four-model analyses. Keep FCN-only results separate.
- The maximum is conditional on this model set and budget. The design measures closed-set linkage between pseudonymous records and does not establish real-world identity. Include the cross-task pooling difference and the LDA preprocessing qualification in limitations.
