# FIGS version history

Release dates are the dates each version's trained models were committed to git
(US Central time), except v4.0, which is dated by when it became the default model in
`Data/models`. Dates and details for v1.0 through v3 were reconstructed from
the git history on 2026-12-23.

| Version | Released | Features | Hazard bags | Summary |
|---|---|---:|---:|---|
| [v4.1](#v41-unreleased) | *unreleased* | TBD | 3 | Pruned features, unused preprocessing skipped |
| [v4.0](#v40-2026-12-24) | 2026-12-24 | 6,560 | 3 | Thunderstorm-only wind labels, data through 2026 |
| [v3](#v3-2026-06-30) | 2026-06-30 | 6,560 | 6 | Peak Intensity Bins, terrain, solar |
| [v2.1](#v21-2026-06-22) | 2026-06-22 | 6,066 | 6 | Retrain with twice the bags |
| [v2](#v2-2026-06-21) | 2026-06-21 | 6,066 | 3 | Lapse rates and surface boundaries |
| [v1.1](#v11-2026-06-18) | 2026-06-18 | 5,086 | 3 | Bagging weight fix, complete model set |
| [v1.0](#v10-2026-06-18) | 2026-06-18 | 5,086 | 1 | First models |

FIGS-W, the wildfire sibling, is versioned separately: see [below](#figs-w).

Numbering: retrained models get a new minor version (v4.0 to v4.1); fixes that do
not retrain anything get a patch version (v4.0.1).

**Impact** lines compare each version with the one before it on the same held-out
Sundays, using US grid cells and the current labels. "Clearly" means the 95% interval
of the difference excludes zero.

## v4.1 (unreleased)

**Impact: moderate for skill, major for speed (expected).** Much faster forecasts from
fewer features and faster smoothing, with v4.1 light the fastest. Two data changes should
help skill: the added quiet hours for tornadoes in quiet setups, and US-only training
near borders and coasts, where v4.0 may forecast too low. US-only calibration should
also raise probabilities by several percent, which helps hazards that run low but hurts
any that still run high. Elsewhere v4.1 should roughly match v4.0, and v4.1 light may give
up some skill. Not scored yet.

Planned; may change before release.

- Fill two gaps found in the v4.0 dataset (see "Known gaps" there): 370 of the
  missing weak-tornado hours, mostly quiet ones, and 100 hours with no severe
  reports. These are built and checked (2.7 million rows). Each is weighted to stand in for similar hours. They are added before
  features are ranked, so that pruning does not drop features that isolated
  tornadoes depend on.
- **Use only US grid cells for training, calibration and scoring.** Storm reports cover
  only the US, but every version so far has counted Canada, Mexico and open water as
  "no event", even when storms happened there. The dataset does not need rebuilding.
  Scoring is done: the version comparison and every score in this file now use US cells
  only, for all versions. Training and calibration change in v4.1. Maps still show
  forecasts outside the US.
- Prune features, at a depth still to be chosen from tests. Labels are the
  same as v4.0. A model with every feature is trained on the same new data, to
  separate the effect of the data from the effect of pruning.
- **Round 1 of the pruning tests (2026-12-24): not usable for choosing a depth.** One
  training run per depth, AUPRC on Saturdays, US cells, hours with 20 or more severe
  reports (tornado through 2025):

  | Features | Tornado | Wind | Hail |
  |---|---:|---:|---:|
  | 6,560 (all) | 0.073 | 0.097 | 0.099 |
  | 4,000 | 0.069 | 0.093 | 0.097 |
  | 2,500 | 0.077 | 0.094 | 0.094 |
  | 1,500 | 0.083 | 0.097 | 0.097 |
  | 1,000 | 0.087 | 0.093 | 0.089 |
  | 600 | 0.078 | 0.095 | 0.093 |
  | 300 | 0.076 | 0.095 | 0.094 |
  | 150 | 0.076 | 0.100 | 0.100 |

  Scores jump around instead of changing steadily with depth, and three runs with the
  same 50 features ranged from 0.068 to 0.079 for tornado. The cause is a training
  fault, described next, that hit some runs harder than others. The feature ranking came
  from an affected model too, so ranking and depths will both be redone.
- **Fix a training fault that breaks some hazard models (done).** It is in the released
  v4.0, which stays as it is, and in round 1 above.
  - **What happens:** a model is 600 small trees, each correcting the last, and nothing
    limited the size of a correction. In the case traced step by step, the first tree
    moved a group of 11,603 tornado and 9,159 no-tornado cells from 0.03% to nearly 100%.
    The second overcorrected and sent part of it, 3,523 real tornado cells included, to
    almost zero. Later trees never fully recovered them.
  - **Why v4.0:** the missing limit is as old as v1.0, but those models stayed within
    safe steps. v4.0 added no-tornado hours that count up to 25 times each. That made
    tornadoes look rarer at the start of training, and the rarer the event, the larger
    the first correction. In small tornado models for leads 1-6, training without those hours,
    or without their extra weight, stopped the overshoot in both runs tried. Dropping only
    v4.1's new hours did not. For wind, the stricter labels also made events rarer.
  - **Fix:** hazard models now limit each correction by default (`--max-delta-step`,
    default 1), and training stops with an error if a model still overshoots. On the
    traced case, the old settings are now refused. In the same test, the limit raised
    tornado AUC from 0.901 to 0.989 and AUPRC from 0.051 to about 0.10. The hour weights
    stay: with the limit, reducing them to at most 5 changed skill very little.
  - Intensity and Peak Intensity Bin models, FIGS-W and v1.0 through v3 are not affected.
- Fix the scoring used in the pruning tests (the version comparison was never affected).
  It calibrated each half of the days separately and pooled the two before computing
  AUPRC, which mixed up the ranking and lowered the scores. AUPRC now uses the
  uncalibrated output; the round 1 table above has the corrected values.
- With the fix, runs with the same 75 features now agree closely in the one lead band
  tested: hazard AUC within 0.0005 and log-loss skill within 0.005. Using every
  "no event" row instead of a third did not help, so depths are compared with one
  training run each.
- Judge pruning depths on steadier scores: log-loss skill and AUC, which use every grid
  cell, with AUPRC as a second check. Every model is also checked for the training fault
  before depths are compared.
- Release two pruned sets, trained on the same data and compared with each other and
  with the full-feature model:
  - **v4.1**: pruned to whichever depth scores best.
  - **v4.1 light**: pruned further for the fastest forecasts, dropping whole groups
    where the skill cost is small (e.g. 100-mile smoothing, gradients relative to one
    storm motion) so that their processing and HRRR fields can be skipped.
- Skip the preprocessing and HRRR fields the pruned models do not need, based on
  each model's own feature list (done). It skips unused
  smoothing and gradients, each CAPE and downdraft CAPE calculation, storm-relative
  winds per storm motion, vertical velocity, and unused surface, soil, reflectivity
  and rotation fields. The code for them stays in place. A model that needs a feature
  the code cannot make now stops with an error; before, it silently got blanks.
- Faster gradients, CAPE and storm-relative winds for every model (done), by not
  repeating work that is the same for every field, parcel or storm motion. On five test forecasts, features agree with the old code to
  rounding error, and pruned feature lists match the full calculation exactly. On the
  one also run through v3, hazard probabilities changed by at most 0.1 percentage points.
- Measured so far, for the feature calculation of one forecast hour on one core. These
  times already include the faster smoothing in both columns. The pruned lists are
  made up, so the real savings depend on what pruning keeps:

  | Features | Before | After |
  |---|---|---|
  | All 6,560 | 22.9 s | 13.2 s |
  | 2,500 at random | 21.5 s | 11.8 s |
  | 600, similar to v4.1 light | 14.7 s | 6.5 s |

  The 600-feature list also needs about 25% less HRRR download.
- Faster spatial smoothing (done): running row sums replace the cell-by-cell circle
  sum, cutting this step from about 16 to 2.5 seconds per member and lead. Checked on
  six real forecasts: features agree to rounding error, and v3 hazard probabilities
  changed by at most 0.02 percentage points. The method applies to every version;
  the v4.0 dataset was built with the old one.
- Test dropping whole feature groups by retraining without each one, judged on
  Saturdays and separately for v4.1 and v4.1 light. Nothing here is decided yet. Smoothed
  fields and their gradients are 6,120 of the 6,560 features.
  - **100-mile smoothing** and its gradients (2,040 features).
  - **Storm motions** (about 1,180 features each). Many of their gradients are nearly
    the same. Correlation of forward gradients, near reports: Corfidi downshear with
    upshear 0.93 and with the 0-6 km mean wind 0.92; upshear with the mean wind 0.75;
    Bunkers right with left 0.44. Three options: drop Corfidi downshear; drop it and
    the mean wind; or drop both Corfidi vectors and keep the mean wind.
  - **25- and 50-mile smoothing**, and groups of fields that need their own HRRR
    download, for v4.1 light if it needs to be faster.
  - **All gradients** (5,310 features, 81% of the total): a last resort, for v4.1 light
    only. This would be a very drastic step that could significantly hurt skill, and
    it may not be needed if the smaller cuts above make v4.1 light fast enough.
- Case map notebook: a four-panel SPC outlook / v3 / v4.1 / v4.1 light figure for the four
  original cases and 6 more weekend events that v3 had already forecast (done; the v4.1 panels fill in once
  the models are trained). Tornadoes newer than the SPC database now get their track and EF
  rating from NWS damage surveys (DAT). On two 2025 outbreaks with final SPC ratings, 57 of
  58 matched tornadoes had the same rating.
- Still to do before release, in order:
  1. Redo the ranking and depth tests with the training fix (running), then the group tests.
  2. Time a full forecast at each candidate depth, then choose the v4.1 and light depths.
  3. Train both with the step limit, US-only cells and the added hours, and decide whether
     the added quiet hours also go into calibration.
  4. Check that skipping unused steps gives identical forecasts for both final models.
  5. Score both on the held-out Sundays, including the added hours, next to every earlier
     version, and rerun the version comparison and case maps.

## v4.0 (2026-12-24)

**Impact: major for wind, moderate for tornado calibration, little change for hail.**
On hours with 20 or more severe reports:

| | AUPRC, v3 | AUPRC, v4.0 | Brier skill, v3 | Brier skill, v4.0 | Forecast/observed, v3 | Forecast/observed, v4.0 |
|---|---:|---:|---:|---:|---:|---:|
| Tornado | 0.069 | 0.074 | 0.002 | 0.042 | 1.42 | 1.06 (0.90-1.31) |
| Wind | 0.041 | 0.133 | -0.122 | 0.079 | 1.94 | 0.82 (0.73-0.94) |
| Hail | 0.136 | 0.138 | 0.085 | 0.084 | 0.91 | 0.91 (0.85-0.98) |

- Wind AUPRC more than tripled and wind now has positive Brier skill, both clearly.
  Significant wind (65+ kt) also clearly improved: AUPRC 0.010 to 0.031.
- Tornado Brier skill clearly improved, mostly from the calibration fix: v3 with only
  its calibration redone scores 0.032 and runs at 1.21 times observed. Ranking (AUPRC) is within noise, including for
  EF2+ tornadoes and in the added EF2+ hours.
- Tornado forecasts of 30% or more verified at 35% for an average forecast of 36%; v3's
  verified at 20% for an average of 43%. v4.0 issues them less often.
- Wind now runs about 18% too low, and hail about 9% too low, as v3 did.
- On the added hours, which mix EF2+ hours with quiet no-tornado hours, tornado
  probabilities still total 3.5 times observed (v3: 4.5). That sample leaves out quiet
  hours with weak tornadoes, so it overstates the problem; v4.1 adds them.
- Counting cells outside the US as the old scores did, forecast/observed is 1.16 for
  tornado, 0.87 for wind and 0.96 for hail, and AUPRC is 0.072, 0.131 and 0.137.

**Done**
- Wind labels accept only thunderstorm wind gust reports (`TSTM WND GST`) at or
  above 50 kt. Non-thunderstorm gusts, damage-only reports and NWS DAT wind
  points no longer count.
- Training period extended from December 2023 to December 2026.
- SPC tornado database updated from the 1950-2023 release to 1950-2025. 2026
  tornadoes use storm reports and DAT tracks until SPC publishes that year.
- Dataset files use zstd compression.
- Prediction can skip spatial means and gradients the model does not use (this
  makes no difference until features are pruned in v4.1).
- Added the 423 hours with EF2+ tornadoes that were missing from the dataset, plus
  488 hours with no tornadoes. Those 488 stand in for all similar quiet hours, so
  they get extra weight in training, capped at 25.
- The dataset now has 3,801 valid hours at 3 leads each: 23.6 million rows.
- New training path (`train --stream`): the 3 bags together use every negative, where
  the old row cap would have skipped whole files.
- Calibration uses every Saturday hour with 20 or more severe reports, where v3 used
  the first 250,000 rows. The added hours are left out of it: they include quiet
  hours without tornadoes but not quiet hours with a weak one, so they would push
  tornado probabilities too low.
- Fixed the probability calibrators: the fit stopped after about 3 steps for very rare
  events, so tornado probabilities in v1.0 through v3 were barely corrected. Wind and
  hail were almost unaffected. See "v3 recalibrated" for what the fix changes.
- Every version from v1.0 on is scored on the same held-out Sundays (US cells only):
  `python -m figs.model.compare`, then `notebooks/06_version_comparison.ipynb`.
- New commands: `relabel-data` and `select-features`; new options:
  `build-data --hours-file` and `train --features`, `--stream`, `--hour-weights` and
  `--resume`. `--bags` now defaults to 3.

**Known gaps** (addressed in v4.1)
- Some hazard models are damaged by oversized training steps (see v4.1), found after
  release. 20 of the 27 overshot on their second tree. On Saturdays, 9 show clear damage
  (6 tornado, 1 wind, 2 hail): AUC as low as 0.92, where healthy ones reach 0.97 to 0.99.
  Averaging the 3 bags hides part of it. The scores above are real, but v4.0 is probably
  weaker than its data and features allow. v4.0 will not be retrained; v4.1 has the fix.
- 2,368 hours with tornadoes through 2025, nearly all EF0-EF1 and with fewer than 20
  severe reports, are not in the dataset. They hold about half of all tornado cells.
  Isolated weak tornadoes are represented on days with plenty of wind and hail, but
  rarely on quiet days, so v4.0 may rank tornadoes in quiet setups too low.
- Hours with no severe reports are 64% of all hours since December 2020, but the
  dataset has only 544 of them. Every earlier version has this gap too, and the
  scores do not measure it.
- 53% of grid cells are outside the US (12% Canada, 6% Mexico, 35% water and other),
  where there are no reports, yet they count as "no event" in training and calibration.
  This affects every version, and scoring too until it was fixed on 2026-12-23. It
  teaches the models that storms near the borders and coasts do not verify, and it made
  forecasts look more excessive than they are: on US cells only, v3's forecast/observed ratio is 1.42 instead of 1.50 for
  tornado (1.21 instead of 1.32 recalibrated), 1.94 instead of 2.04 for wind, and 0.91
  instead of 0.95 for hail.

## Problems found later in v1.0 through v3

Found in December 2026, after these versions were released. None of the models were
retrained, so the released versions still have them.

- **Calibration stopped too early.** The fit quit after about 3 steps for very rare
  events, so tornado probabilities were barely corrected. Wind and hail were almost
  unaffected. Fixed in v4.0; "v3 recalibrated" shows the effect.
- **Wind labels counted the wrong reports.** Any gust of 50 kt or more counted, including
  gusts not from thunderstorms. v3 also added damage survey wind points, whose times are
  unreliable. Wind probabilities in v3 run about twice too high. Fixed in v4.0.
- **Cells outside the US counted as "no event".** Storm reports cover only the US, but 53%
  of grid cells are outside it. This affected training, calibration and the scores first
  made for these versions. Scores in this file are now US-only; training and calibration
  change in v4.1.
- **Quiet hours were missing.** Training used almost only hours with 20 or more severe
  reports. Isolated weak tornadoes and hours with no reports are barely represented, and
  hours with an EF2+ tornado but few other reports were left out. v4.0 added the EF2+
  hours; v4.1 adds a weighted sample of the quiet ones.
- **Some data went unused.** The documented training command capped the rows read, which
  skipped whole data files, and calibrated on the first 250,000 Saturday rows. Fixed in v4.0.

The training fault found in v4.0 (oversized training steps) does **not** affect them. All
171 released hazard models were checked on Saturday data: bags of the same model agree to
within 0.004 AUC, and none shows the giant steps seen in v4.0.

## v3 (2026-06-30)

**Impact: minor for skill, major for products.** Adds Peak Intensity Bins, but no
hazard's skill changes clearly from v2.1 (tornado and hail AUPRC +1% and under 1%, both
within noise).

- **Peak Intensity Bin (PIB) models:** a new 1-7 peak-intensity scale for each
  hazard, with its own plots.
- NWS Damage Assessment Toolkit (DAT) data added to the labels: surveyed tornado
  tracks and winds, and wind damage points.
- 494 new features: 10 static terrain fields with their spatial means and
  gradients, and 4 clear-sky solar fields.
- After release, also on 2026-06-30: PIB plots label the actual intensity ranges,
  and report caches saved before a day was complete are downloaded again.
- **v3 recalibrated** (2026-12-23, for comparison only, not a release): the same v3
  models with only the probability calibrators refit after the calibration fix listed
  under v4.0. It appears in the version comparison notebook; the calibrators are in
  `Data/calib_v3_refit`, and `Data/models` still has the original ones.
  - On the held-out Sundays, tornado Brier skill rises from 0.002 to 0.032 and
    forecast / observed falls from 1.42 to 1.21. AUPRC barely moves (0.069 to 0.070).
  - So the decline in tornado Brier skill from v1.0 (0.028) to v3 was mostly this bug,
    which left the highest probabilities much too high, and not worse models.
  - The remaining 1.21 is not clearly too high (95% interval 0.99 to 1.57) and depends
    heavily on a few days: leaving out the five worst gives 1.05.
  - Wind is unchanged at about 2 times too high. That comes from the old wind labels.

## v2.1 (2026-06-22)

**Impact: moderate, mixed.** Hail clearly better (AUPRC +7%). Tornado ranking
unchanged, but its Brier skill clearly drops (0.023 to 0.005), mostly from the
calibration bug fixed in v4.0.

- Retrained with 6 hazard bags instead of 3. Same features as v2.

## v2 (2026-06-21)

**Impact: minor.** No clear change from v1.1 for any hazard, despite 980 new features.

- 980 new features: 5 lapse-rate layers and 15 surface-boundary fields (gradients
  of 2 m temperature, 2 m dewpoint and 10 m wind), with their spatial means and
  gradients.
- New `augment-data` command to add features to an existing dataset.
- Truncated HRRR downloads are detected and fetched again.

## v1.1 (2026-06-18)

**Impact: major.** The clearest gain so far: AUPRC up 20% for wind and 9% for hail.
Tornado is up 20%, but within noise. Wind probabilities run higher, so wind Brier
skill gets worse.

- Fixed bagging weights: negatives are now weighted up to account for each bag
  seeing only a share of them.
- All three lead bands now have a full set of 3 bags.
- Predictions are cached as netCDF.
- Added lower probability levels (tornado 1%, wind and hail 2%) and extended the
  probability-to-category tables.

## v1.0 (2026-06-18)

**Impact: baseline.** The first working models, and the weakest at ranking all three
hazards.

- Its tornado and hail probabilities run low (0.76 and 0.66 times observed). It has the
  same calibration bug as v1.1 to v3, whose tornado probabilities run high.
- First trained models. The commit was not labeled with a version; "v1.0" is
  inferred from v1.1, which followed later the same day.
- Tornado, wind and hail probabilities plus conditional intensity, for forecast
  hours 1-6, 7-12 and 13-18, trained on time-lagged HRRR data with LightGBM.
- Predictions used a single unbagged model per hazard and lead band. Some bagged
  models were also committed, but not a full set, and they were not used.

## FIGS-W

- **First models (2026-06-23):** wildfire probability and conditional fire size
  for the same three lead bands, using 2,575 features. The code was added on
  2026-06-22.
- **2026-06-24:** prediction cache fix, with predictions now saved as netCDF.
