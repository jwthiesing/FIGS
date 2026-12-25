# FIGS version history

Release dates are the dates each version's trained models were committed to git
(US Central time), except v4.0 and v4.1, which are dated by when they became the default
model in `Data/models`. Dates and details for v1.0 through v3 were reconstructed from
the git history on 2026-12-23.

| Version | Released | Features | Hazard bags | Bug fixes | Changes | Summary |
|---|---|---:|---:|---:|---:|---|
| [v4.2](#v42-planned) | *planned* | - | - | - | - | Better wind CIG, steadier outbreak probabilities |
| [v4.1](#v41-2026-12-24) | 2026-12-24 | 600 | 3 | 5 | 8 | Training fix, 600 features, much faster forecasts |
| [v4.0](#v40-2026-12-24) | 2026-12-24 | 6,560 | 3 | 4 | 7 | Thunderstorm-only wind labels, data through 2026 |
| [v3](#v3-2026-06-30) | 2026-06-30 | 6,560 | 6 | 2 | 3 | Peak Intensity Bins, terrain, solar |
| [v2.1](#v21-2026-06-22) | 2026-06-22 | 6,066 | 6 | 0 | 1 | Retrain with twice the bags |
| [v2](#v2-2026-06-21) | 2026-06-21 | 6,066 | 3 | 1 | 2 | Lapse rates and surface boundaries |
| [v1.1](#v11-2026-06-18) | 2026-06-18 | 5,086 | 3 | 1 | 3 | Bagging weight fix, complete model set |
| [v1.0](#v10-2026-06-18) | 2026-06-18 | 5,086 | 1 | - | - | First models |

Counts cover the items listed under each version. A bug fix corrects something that worked
wrongly; anything else, such as new data, features, tools or speedups, is a change. Notes,
test results and known gaps are not counted.

**Model settings by version.** Features / trees, for each type of model:

| Version | Probability | Conditional intensity (CIG) | Peak Intensity Bins (PIB) |
|---|---:|---:|---:|
| v4.1 | 600 / 600 | 150 / 50, wind 10 | 150 / 50, wind 10 |
| v4.0 | 6,560 / 600 | 6,560 / 600 | 6,560 / 600 |
| v3 | 6,560 / 600 | 6,560 / 600 | 6,560 / 600 |
| v2.1 | 6,066 / 600 | 6,066 / 600 | none |
| v2 | 6,066 / 600 | 6,066 / 600 | none |
| v1.1 | 5,086 / 600 | 5,086 / 600 | none |
| v1.0 | 5,086 / 600 | 5,086 / 600 | none |

Probability trees are per bag; CIG and PIB trees are per bin, and those models are not
bagged. Each tree is at most 6 splits deep with up to 48 leaves in every version.
These are read from the models themselves. The v4.1 settings were chosen from tests on Saturdays.

**Exact periods, v4.0 and v4.1**

| | v4.0 | v4.1 |
|---|---|---|
| **Training** (Monday to Friday) | 2020-12-07 21Z to 2026-12-22 20Z, 2,748 hours | 2020-12-07 21Z to 2026-12-22 20Z, 3,038 hours |
| **Calibration** (Saturday) | 2020-12-19 15Z to 2026-08-29 22Z, 415 hours | same as v4.0 |
| **Scoring, busy hours** (Sunday) | 2020-12-20 11Z to 2026-09-20 00Z, 364 hours | same as v4.0 |

Times are valid hours in UTC. These are the first and last hours used; the hours in between are a
selection, not every hour. Tornado scoring stops at the end of 2025.

FIGS-W, the wildfire sibling, is versioned separately: see [below](#figs-w).

Numbering: retrained models get a new minor version (v4.0 to v4.1); fixes that do
not retrain anything get a patch version (v4.0.1).

**Impact** lines compare each version with the one before it on the same held-out
Sundays, using US grid cells and the current labels. "Clearly" means the 95% interval
of the difference excludes zero.

## v4.2 (planned)

Nothing here has been started. Settings are chosen on Saturdays, then scored once on the
held-out Sundays against v4.1.

1. **Wind CIG.** It has no useful skill, puts nearly everything at CIG1, and in outbreaks missed 27
   of 28 gusts of 74+ kt.
   - **Leave out in-person estimates.** Train wind CIG and PIB without gusts estimated by people on the
     scene, but keep estimates from NWS storm surveys. The weather inputs do not change; the raw
     reports' measured/estimated flag and source have to be carried into the labels. Keep it only
     if wind CIG skill clearly improves.
   - **Then test damage survey (DAT) wind points, only where the time is proven.** A point needs an
     independent, timed report of the same storm (a gust, wind damage or storm survey report) close
     enough in space and time, and takes its time from that report. Points without one stay out.
     Set the matching limits by checking them on reports whose times are known. Use the points
     for CIG and PIB only, so the wind probabilities and their calibration are not affected.
     Tested separately from the step above, to show which one helped.
   - **Recheck features and trees** on the new labels. More trees made wind intensity worse in v4.1's
     tests, which fits noisy labels.
2. **Tornado probabilities from one outbreak to the next.** Over 20 mapped tornado cases v4.1's
   total is about right (1.07 times observed), but five cases were under 0.7 and five over 1.9.
   Three of the five low ones are among the most violent (2021-12-10, 2023-03-31, 2025-03-14). First
   check whether that pattern holds on days picked by the forecast, not by what happened.
3. **Tornado CIG near outbreaks.** v4.1 gave a 34% chance that the strongest tornado nearby is EF2+;
   53% was observed.
   - **Time long tracks hour by hour.** The whole track now counts in the hour the tornado started.
     Later hours usually still count as a tornado, from storm reports along the track, but those have
     no EF rating, so they are left out of CIG training. Worst case, 2021-12-10 (22Z-09Z), against
     tracks timed from those reports:

     | Grid cells counted as hits, all 12 hours | Current | Correctly timed | Current hits in the wrong hour | Correct hits missing |
     |---|---:|---:|---:|---:|
     | Any tornado | 1,400 | 1,391 | 10% | 10% |
     | EF2+ | 847 | 991 | 19% | 31% |

     The Mayfield EF4 covered 135 cell-hours after its first hour; 105 are labeled as a tornado and none
     as EF4.
   - **How:** give each part of a track, and its rating, the hour the tornado was there. Fit the speed
     to the storm reports along the track (that day's long tracks moved at a steady 49-65 mph), and use a
     typical speed where there are too few. Do the same for DAT tracks, which set tornado PIB.
   - **This is a CIG fix, not a probability fix.** v4.1 forecast 0.47 times the observed tornado hits that
     day with either set of labels, so timing does not explain the low outbreak totals in item 2.
   - **Use the corrected labels everywhere:** training weekdays, calibration Saturdays and scoring
     Sundays, for tornado probability, CIG and PIB. Never mix old and new labels. Score v4.1 again on
     the corrected Sundays, so both versions are judged by the same ones; its published scores used the old
     labels and stay as they are, marked as such.
   - **Check when rebuilding:** the dataset keeps only a sample of the cells with no event, so some
     newly counted cells may be missing and those hours would need preprocessing again. The hours added
     to cover every EF2+ tornado also have to be picked again with the corrected times.
   - How much this improves CIG is not known; only one day has been checked.
4. **Whether v4.1 draws too much tornado CIG3.** Over the 67 mapped cases, 25% of its 2%+ tornado area is
   CIG3, against 6% for practically perfect.
   - **Not proof of a problem yet.** Practically perfect only hatches near strong tornadoes that happened, and
     the maps show v4.1's highest hour. Where tornadoes did occur in its CIG3, 38% were EF2+ (41% expected).
     Item 3 also points the other way: near outbreaks its EF2+ chance is too low.
   - **What to check:** compare hour by hour instead of by the period's highest hour; check the EF2+ share inside
     CIG3 separately at low (2-5%) and high (15%+) tornado probabilities; and use days picked by the
     forecast, including ones where no strong tornado happened. Repeat after the track timing fix in item 3,
     which changes the labels CIG is trained on.
   - Change CIG3 only if its EF2+ share turns out too low, not to match practically perfect's area.
5. **Totals that run high:** quiet hours (1.6 to 1.9 times observed), and tornado and hail near
   borders and coasts (2.0 and 1.4 times).

**Not planned**
- **Changing the CIG bins.** They match SPC's.
- **Extra weight for rare high-end gusts.** Any weight would be arbitrary, and it would distort the
  calibration.
- **Station density as an input.** Any measure of it may not match the stations actually operating,
  and could add local biases that would be hard to recognize.

**Estimated gusts.** 30,680 severe thunderstorm gusts (50+ kt), December 2020 to December 2026:

| Source | Reports | 65+ kt | 83+ kt | At exactly 60, 70, 80, 90 or 100 mph |
|---|---:|---:|---:|---:|
| Measured by a station | 20,234 | 1,777 | 95 | 14% |
| Measured, reported by a person | 5,235 | 616 | 27 | 23% |
| Estimated by a person | 4,564 | 425 | 13 | 80% |
| Estimated in a storm survey | 144 | 132 | 37 | 66% |
| Estimated, station listed as source | 478 | 45 | 3 | 17% |

- **In-person estimates are noisy more than shifted.** Against the nearest station gust within 25
  miles and 30 minutes they average 2.3 kt higher, but stations compared with each other the same
  way average 1.9 kt. When a person estimated 65+ kt, a station nearby also had 65+ kt 34% of the
  time; for a station's own 65+ kt gust, 49%. This cannot rule out overestimates where no station
  was close.
- **Storm surveys cover the worst damage.** They average about 19 kt above the strongest station
  nearby and are 21% of all 83+ kt gusts.

## v4.1 (2026-12-24)

**Impact: major for speed, moderate for wind, hail and intensity skill, and probably moderate
for tornado skill.** Trained, scored on the held-out Sundays and released on 2026-12-24.

Busy hours (the same 364 Sunday hours as v4.0's table), US cells. "Clear" means the 95%
interval of v4.1 minus v4.0 excludes zero:

| | AUPRC, v3 recal. | AUPRC, v4.0 | AUPRC, v4.1 | Brier skill, v4.0 | Brier skill, v4.1 | Forecast/observed, v4.0 | Forecast/observed, v4.1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tornado | 0.070 | 0.074 | 0.087 | 0.042 | 0.048 | 1.06 | 1.19 (1.00-1.49) |
| Wind | 0.041 | 0.133 | **0.154** | 0.079 | **0.090** | 0.82 | 0.86 (0.76-0.99) |
| Hail | 0.136 | 0.138 | **0.152** | 0.084 | **0.092** | 0.91 | 0.99 (0.93-1.07) |

- **Wind and hail** clearly improve on v4.0 in both scores (bold). Significant wind (65+ kt)
  does too: AUPRC 0.031 to 0.041.
- **Tornado** scores higher, but on busy hours alone the gain is just within noise (AUPRC
  difference -0.001 to +0.030). With the added quiet and weak-tornado hours included, it is
  clear: AUPRC 0.064 to 0.075. Ranking of EF2+ tornadoes did not change.
- **Intensity and Peak Intensity Bins:** ranked probability skill, where 0 is always guessing the
  average mix. Hail and wind clearly improve; wind only reaches zero, so it has no useful skill.

  | | CIG, v4.0 | CIG, v4.1 | PIB, v4.0 | PIB, v4.1 |
  |---|---:|---:|---:|---:|
  | Tornado | 0.052 | 0.076 | -0.004 | 0.045 |
  | Wind | -0.094 | **-0.006** | -0.107 | **-0.005** |
  | Hail | 0.024 | **0.061** | -0.001 | **0.059** |

- **Quiet hours still run high.** On the added hours, forecast/observed is 1.60 for tornado, 1.60
  for wind and 1.85 for hail (v4.0: 1.49, 1.61 and 1.98).
- **Tornado outbreaks, v3 vs v4.1.** 19 outbreaks (5 or more EF2+ tornadoes from 12Z to 12Z),
  167 dataset hours on UTC Saturdays and Sundays, 2021-2025. Neither version trained on them, but
  Saturdays were used to calibrate both and to choose v4.1's size. v3 is as released. Picking
  days by what happened makes any forecast look low. Bold: 95% range of the change excludes zero.

  | | AUPRC | Brier skill | Forecast/observed |
  |---|---|---|---|
  | Tornado | 0.175 to 0.193 | 0.058 to **0.120** | 1.30 to **0.87** |
  | Wind | 0.060 to **0.171** | -0.009 to **0.099** | 2.01 to **1.01** |
  | Hail | 0.118 to **0.153** | 0.074 to **0.090** | 0.97 to 1.09 |

  - **Most of the tornado Brier gain is calibration.** Against v3 recalibrated (0.102, 0.98), it is
    just within noise. v4.1's tornado percentages verified closely up to 35-45%; v3's 30-45%
    verified 20%. The 10 Sunday outbreaks alone give 1.48 to 1.01.
  - **v4.1's peaks are lower.** Average tornado probability at EF2+ cells went from 20% to 13%.
  - **Mapped cases, all mapped hours:** over 20 tornado cases forecast/observed went from 1.58 to
    1.07. v4.1 was lowest on 2025-06-20 (0.39), 2022-03-05 (0.54), 2021-12-10 (0.57), 2025-03-14
    (0.62) and 2023-03-31 (0.64), and highest on 2025-05-16 (2.52) and 2025-04-05 (2.36). These
    include quieter hours that the table above leaves out, which raises the totals.
  - **Tornado CIG improved.** Ranked probability skill went from -0.32 to -0.06 and hail from -0.06
    to 0.07, both clear; wind did not change. EF2+ share of tornadoes in CIG1 / 2 / 3 areas:
    v3 30 / 35 / 37%, v4.1 19 / 26 / 42% (expected 20 / 30 / 41%). 37 of 51 EF3+ tornadoes in the
    v4.1 risk area were in CIG3; for v3, 9 of 50.
  - **v4.1 uses tornado CIG3 far more.** Over the 10 weekend cases and 13 added outbreaks on the case
    maps, its CIG3 area is 3.5 times v3's: 42% of the 2%+ tornado area, up from 11%. It holds 154 of
    199 EF2+ tornadoes (v3: 66), and 38% of the tornadoes in it were EF2+ (v3: 44%, expected 41%).
    These days were mostly picked for strong tornadoes, which flatters a higher CIG.
    On the six smaller days CIG3 stayed small in both: at most 8% of the area for v3 and 13% for v4.1,
    whose largest was 2026-12-22, a day with an EF3.
  - **It is still too weak near the tornadoes.** Predicted chance that the strongest tornado within
    25 miles is EF2+: v3 16%, v4.1 34%, observed 53%.
  - **Wind CIG lost its higher levels.** v3 put 13 of 26 gusts of 74+ kt in CIG2; v4.1 put 27 of 28 in
    CIG1.
- **Near the US edge** (cells within 100 km of a border or coast, busy hours), US-only training
  raised tornado probabilities by 41%, against 9% in the interior, so the false "no events"
  outside the US had been holding them down. AUPRC there rose from 0.058 to 0.100 for tornado
  and 0.113 to 0.181 for wind (not tested for significance). But totals there now run high:
  forecast/observed is 1.99 for tornado (v4.0: 1.41) and 1.44 for hail (1.31); wind is 1.00
  (0.93). Part of that may be missing reports offshore and across the border.
- **CIG hatching covers more area than v3's, and it verifies.** Over ten of the map cases, CIG1 or
  higher covers 97% of the wind risk area (v3: 51%), 96% for tornado (v3: 76%) and 71% for hail
  (v3: 32%). Share of reports inside each forecast level that were significant (EF2+, 65+ kt,
  2+ in), on busy Sunday hours, against the share that level stands for:

  | | <CIG1 | CIG1 | CIG2 | CIG3 |
  |---|---:|---:|---:|---:|
  | Tornado: expected | 7% | 20% | 30% | 41% |
  | Tornado: v3 | 18% | 18% | 18% | too few |
  | Tornado: v4.1 | 0% | 9% | 28% | 24% |
  | Wind: expected | 6% | 13% | 23% | 34% |
  | Wind: v3 | 12% | 14% | 19% | too few |
  | Wind: v4.1 | 0% | 13% | too few | none |
  | Hail: expected | 8% | 17% | 25% | 33% |
  | Hail: v3 | 13% | 21% | 29% | 32% |
  | Hail: v4.1 | 6% | 15% | 25% | 31% |

  - Hail matches at every level. Wind is CIG1 nearly everywhere, which is right on average (13%)
    but does not separate stronger setups from weaker ones.
  - Tornado sorts weak from strong, which v3 did not, but CIG1 and CIG3 may be a level too high.
    With about 205 rated tornadoes, CIG3's 24% could be anywhere from 3% to 56%.
  - The CIG cut points stay as they are. Quiet hours were not checked.
- **Speed:** a 12-hour forecast (2026-10-22 12Z, 8 workers, files already downloaded) takes
  **43 seconds** from start to finish. v3 took at least 11.4 minutes for the same run with the old
  code, including some downloads. Most of the gain comes from the faster tree code, which
  speeds up older models too.
- **v4.1 light was dropped (2026-12-24).** With the faster tree code it would save only about
  15 seconds on a 12-hour forecast, would not shrink the HRRR download, and would lose some
  skill for wind and hail.

**5 bug fixes:** training step limit, missing features silently left blank, pruning-test
scoring, US-only cells for training, calibration and scoring, and weak reports drawn as severe
on the case maps.

**8 changes:** skipping unused preprocessing, faster smoothing, faster gradients and CAPE,
faster tree evaluation, the case map comparison, added quiet hours, pruned features, and
fewer CIG and PIB trees.

Everything below is done unless it says otherwise.

- **Settings chosen (2026-12-24), and why.** Every choice was judged on Saturdays with one
  training per setting; Sundays were not used.

  | Model | Features | Trees | Basis |
  |---|---:|---:|---|
  | Probability, all hazards | 600 | 600 per bag | 600 features average the same as 1,000 (43.8) and slightly above all 6,560 (43.6). 600 trees beat 300 by about 0.4 for wind and hail and do not hurt tornado |
  | CIG and PIB, tornado and hail | 150 | 50 per bin | 150 is best or close to it for tornado; 75 is slightly better for hail, mostly within noise. More trees overfit |
  | CIG and PIB, wind | 150 | 10 per bin | Skill is near zero at best and falls with every tree added |

  Both Corfidi storm motions are left out, and 100-mile smoothing is kept (see the group
  tests below). The test tables are below.
- Fill two gaps found in the v4.0 dataset (see "Known gaps" there): 370 of the
  missing weak-tornado hours, mostly quiet ones, and 100 hours with no severe
  reports. These are built and checked (2.7 million rows). Each is weighted to stand in for similar hours. They are added before
  features are ranked, so that pruning does not drop features that isolated
  tornadoes depend on.
- **Use only US grid cells for training, calibration and scoring.** Storm reports cover
  only the US, but every version so far has counted Canada, Mexico and open water as
  "no event", even when storms happened there.
  The version comparison and every score in this file now use US cells
  only, for all versions, and v4.1 is the first trained and calibrated on them alone. Maps still show
  forecasts outside the US.
- Prune features to the depths above. Labels are the
  same as v4.0. No v4.1 model with every feature was trained; the full-feature run in
  the pruning tests is the reference for choosing depths.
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
  from an affected model too, so ranking and depths were both redone (round 2).
- **Round 2 of the pruning tests (2026-12-24, with the training fix): skill holds down to
  about 300 to 600 features.** Log-loss skill (x100, higher is better) after a two-number
  calibration, on the same Saturday hours as round 1. One run per depth, 300 run twice:

  | Features | Tornado | Wind | Hail | Mean |
  |---|---:|---:|---:|---:|
  | 6,560 (all) | 46.2 | 42.5 | 41.9 | 43.6 |
  | 2,500 | 46.4 | 42.5 | 41.9 | 43.6 |
  | 1,500 | 46.4 | 42.5 | 41.9 | 43.6 |
  | 1,000 | 46.8 | 42.5 | 42.0 | 43.8 |
  | 600 | 47.0 | 42.4 | 42.0 | 43.8 |
  | 300 | 46.9 | 42.1 | 41.9 | 43.6 |
  | 300, repeat | 46.9 | 42.0 | 41.8 | 43.6 |
  | 150 | 46.7 | 41.6 | 41.4 | 43.2 |
  | 75 | 45.8 | 39.8 | 40.6 | 42.1 |

  - The repeat differs by at most 0.1, and all 27 trainings passed the fault check.
  - Differences from the full model at 600 and above are within the 95% range. At 300, wind
    is slightly worse (0.4 to 0.5); at 150, wind (1.0) and hail (0.5) are; at 75 both clearly are.
  - **Chosen: 600 features for the v4.1 probability models.** 600 has
    the same average as 1,000 (43.8, against 43.6 for the full model). 300 gives up 0.4 to 0.5
    on wind. Going past 1,000 scores no better. With the faster tree code below, speed
    differs by only about 0.3 minutes between 300 and 1,000. These sizes are for the hazard
    models; intensity and Peak Intensity Bin models have their own test below.
  - Treat the smaller sets as tied with the full model for tornadoes, not better. Their gain
    repeats in a second run but comes almost entirely from four outbreaks (2021-12-11,
    2023-04-01, 2025-03-15 and 2025-06-21), and is about zero without each model's three best
    days. The EF2+ gain (1.3 to 1.9 at 300 to 1,000 features) also shrinks, to 0.1 to 0.8.
    The full model was run only once. A likely but untested reason for any real gain: with
    thousands of features and few tornadoes, trees pick up more chance patterns.
  - These models train on one of three data samples each, so the final averaged models should
    score higher, which may help larger sets a little more. Saturdays were used to choose, so
    only Sundays will give a fair score.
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
- Release one pruned set, with the best balance of skill and speed among the top-scoring
  depths, and compare it with v4.0. A second, smaller set (v4.1 light) was planned and then
  dropped: 150 features need the same HRRR downloads as 600, and the faster tree code leaves
  it only about 15 seconds faster (estimate).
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
  | 600, chosen for speed | 14.7 s | 6.5 s |

  The 600-feature list also needs about 25% less HRRR download.
- Faster spatial smoothing (done): running row sums replace the cell-by-cell circle
  sum, cutting this step from about 16 to 2.5 seconds per member and lead. Checked on
  six real forecasts: features agree to rounding error, and v3 hazard probabilities
  changed by at most 0.02 percentage points. The method applies to every version;
  the v4.0 dataset was built with the old one.
- **Much faster forecasts for every version (done).** LightGBM sent one grid cell at a time
  through thousands of trees, reloading them from memory for each cell. `figs/model/trees.py`
  now runs a block of cells through one tree at a time. A 12-hour forecast (2026-10-22 12Z, 8
  workers, files already downloaded, stand-in models) dropped from 5.3 to **1.5 minutes** with
  1,000 features and from 4.5 to **1.2 minutes** with 300. Every grid in both forecasts is
  identical to before, and so are the raw scores of the v3 and v4.0 models tried, including
  with blank inputs. It uses `numba`; without it, forecasts fall back to the old, slower way.
  - An earlier idea, giving each worker its own share of the cores, did not help and was
    dropped. Too many threads was not the problem.
  - For comparison, file times show past 12-hour v3 forecasts took at least 10 to 12 minutes,
    and up to 16, including downloads. v3 has not been timed with the new code.
- **Test fewer trees (done).** Before the speedup above,
  running the models took most of a forecast's computing time: per forecast hour on one core,
  about 142 s with 300 features and 157 s with 1,000 (stand-in models), against about 9 s to
  read files and calculate features. Cost depends mostly on how many trees are run, and the
  intensity and Peak Intensity Bin models checked have 2,400 to 4,200 each (600 per bin).
  Log-loss skill (x100) by tree count, 300 features, average of the three lead bands, one
  training each, Saturdays. Hazard rows use hours with 20 or more severe reports. For
  intensity and Peak Intensity Bins (PIB), trees are per bin and 0 means no better than always
  guessing the average mix:

  | Trees | 25 | 50 | 100 | 200 | 300 | 400 | 600 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Tornado probability | - | - | 43.2 | 46.8 | 47.0 | 46.9 | 46.9 |
  | Wind probability | - | - | 38.7 | 41.2 | 41.7 | 41.9 | 42.1 |
  | Hail probability | - | - | 39.0 | 41.3 | 41.6 | 41.7 | 41.9 |
  | Tornado intensity | 11.3 | 11.9 | 9.7 | 5.1 | 1.5 | -1.3 | -6.5 |
  | Tornado PIB | 6.9 | 6.9 | 4.4 | -0.6 | -4.1 | -7.2 | -10.8 |
  | Hail intensity | 4.0 | 4.8 | 4.3 | 3.2 | 2.1 | 1.0 | -1.8 |
  | Hail PIB | 3.7 | 4.1 | 3.8 | 2.5 | 1.1 | -0.5 | -4.2 |
  | Wind intensity | -0.8 | -2.2 | -4.5 | -7.8 | -11.5 | -15.5 | -22.3 |
  | Wind PIB | -0.9 | -2.5 | -4.8 | -8.5 | -12.7 | -16.5 | -23.7 |

  - **Intensity and PIB models have far too many trees.** They learn the training events by
    heart. About 50 per bin is best for tornado and hail.
  - **Wind intensity and wind PIB never beat guessing the average mix.** Fewer trees limits
    the harm but does not make them useful; the cause is not known yet.
  - The pattern is the same with 1,000 features. At 600 trees, tornado, wind and hail
    probability score 46.8, 42.5 and 42.0, and at 300 trees 46.8, 42.1 and 41.6. Intensity
    and PIB are again best at 25 to 50 per bin, and mostly score lower than with 300 features
    (tornado intensity 10.5 against 11.9 at 50).
  - Tornado probability levels off by 200 to 300 trees. Wind and hail gain 0.3 to 0.4 more
    from 300 to 600. **Chosen: 600 for all three.** Tornado does not need them, but they
    do no harm and take only a second or two.
- **Test the feature count for the intensity and Peak Intensity Bin models (done).** Log-loss
  skill (x100) at 50 trees per bin, average of the three lead bands, one training each,
  Saturdays. 0 means no better than always guessing the average mix:

  | Features | 75 | 150 | 300 | 600 | 1,000 |
  |---|---:|---:|---:|---:|---:|
  | Tornado intensity | 11.4 | 12.3 | 11.9 | 11.4 | 10.5 |
  | Tornado PIB | 8.3 | 8.2 | 6.9 | 6.0 | 6.5 |
  | Hail intensity | 5.4 | 4.7 | 4.7 | 4.1 | 4.2 |
  | Hail PIB | 4.6 | 4.0 | 4.1 | 3.8 | 3.4 |
  | Wind intensity | -2.3 | -2.7 | -2.3 | -2.3 | -2.0 |
  | Wind PIB | -3.1 | -2.4 | -2.5 | -1.7 | -2.3 |

  - Small sets do best. Tornado PIB is clearly worse at 600 and 1,000 features than at 150;
    most other differences are within noise. 25 to 75 trees per bin score about the same for
    hail, and 50 is best for tornado.
  - **Chosen:** 150 features for both, with 50 trees per bin for tornado and hail and 10 for
    wind, which gets worse with every tree added. All 150 are among the 600 the probability
    models use, so they add no processing.
  - **Wind intensity has almost no signal.** Its best score is 0.4, with 10 trees. In one check
    (leads 1-6), the model could barely tell a 65+ kt gust from a weaker severe one: AUC 0.57,
    where 0.5 is a coin flip, against 0.81 for EF2+ tornadoes and 0.72 for 2+ inch hail.
    Moving its forecast toward the average mix does not help either. The cause may be the
    reports, since many gusts are estimated or fall between instruments, but that is untested.
- **Test dropping whole feature groups by retraining without each one (done).** Dropped
  features are replaced by the next ones in the ranking, so the count stays the same. Mean
  log-loss skill (x100) over the three hazards, Saturday hours with 20 or more severe reports
  and all Saturday hours; one training each, all passed the fault check:

  | Dropped | 600, busy | 600, all | 150, busy | 150, all |
  |---|---:|---:|---:|---:|
  | Nothing | 43.8 | 43.2 | 43.2 | 42.7 |
  | 100-mile smoothing | 43.6 | 42.8 | 43.0 | 42.2 |
  | Corfidi downshear | 43.6 | 43.0 | 43.3 | 42.8 |
  | Corfidi downshear and mean wind | 43.7 | 43.0 | 43.4 | 42.8 |
  | Both Corfidi vectors | 43.8 | 43.2 | 43.4 | 42.9 |

  - **Both Corfidi vectors can go at either size** with no measurable loss.
    **Decided: v4.1 drops them** and keeps the mean wind and Bunkers motions.
  - **Decided: keep 100-mile smoothing.** Dropping it costs 0.2 on busy hours and 0.4 to
    0.5 on all hours. Most single-hazard losses are within noise, but nearly all point the
    same way.
- Feature groups considered. Smoothed fields and their gradients are 6,120 of the 6,560
  features.
  - **100-mile smoothing** and its gradients (2,040 features).
  - **Storm motions** (about 1,180 features each). Many of their gradients are nearly
    the same. Correlation of forward gradients, near reports: Corfidi downshear with
    upshear 0.93 and with the 0-6 km mean wind 0.92; upshear with the mean wind 0.75;
    Bunkers right with left 0.44. Three options: drop Corfidi downshear; drop it and
    the mean wind; or drop both Corfidi vectors and keep the mean wind.
  - **25- and 50-mile smoothing, and all gradients** (5,310 features): not tested. They were
    considered only for v4.1 light. Dropping every gradient would be a drastic step that
    could significantly hurt skill.
- **Case map notebook.** Four original cases show SPC, v1.1, v3 and v4.1. A second
  set shows practically perfect verification, SPC, v3 and v4.1 for those four, six more
  weekend events that v3 had already forecast, and 13 more tornado outbreaks from 2021 to 2025. Of
  the 19 outbreaks scored above, only 2023-05-12 is not mapped: just its last hours fall outside the
  training data. Last are six smaller tornado days since v3's release (2026-09-30 to 2026-12-22),
  mostly weekdays. None of their mapped hours are in the dataset; v4.1 trained on one earlier hour of
  the day for four of them. Twenty days have three-panel maps without v3 (hours v4.1 trained on, of
  12): 2021-07-19 (0), 2024-04-25 (3 of 18), 2024-04-26 (7), 2024-10-09, Hurricane Milton (6),
  2025-04-01 (1), 2025-06-08 (4), 2025-10-18 (0), 2026-06-09 (8), 2026-06-11 (6),
  2026-06-17 (11 of 18), 2021-03-13 (0), 2024-11-02 (0 of 18), 2026-03-06 (1 of 18), 2026-10-11 (0),
  2026-12-06 (0 of 18), 2022-04-29 (4), 2026-04-17 (5), 2026-06-21 (2 of 18),
  2023-05-11 (2) and 2025-03-30 (4). Those with 4 or more are
  not a test of its skill. Eighteen more three-panel maps cover 11 tropical cyclones from 2021 to 2026
  (scores below). The notebook now shows
  only the cases you pick, from figures kept in `Data/products/case_maps`; a map is redrawn only when
  its case, reports, forecasts or drawing code change. Its last section maps any run, hours and panels
  you choose, and says how many of the hours v3 and v4.1 trained on. Every case map is now framed on the storm
  reports plus a margin, ignoring stray ones, and maps with no reports and no risk areas are
  skipped. Observed tracks use Wikipedia's rating colors, with EF5 separate from EF4.
  Tornadoes newer than the SPC database now get their track and EF rating from NWS damage surveys (DAT). On two 2025 outbreaks with final SPC ratings, 57 of
  58 matched tornadoes had the same rating.
  - **Tropical cyclone tornadoes.** v4.1 was scored near 12 storms (the 18 new runs, Milton and
    2026-10-11), hour by hour. In the 285 hours it did not train on, it forecast 3.1 times as many tornado
    cells as occurred, against 1.3 times in the other mapped cases, and 7.6% of its 15%+ cells had a tornado
    against 23%. Part of that is the sample: every weekday hour with an EF2+ went to training, so the hours left
    over are the quieter ones. Counting the trained hours too, it is 2.6 times against 1.3. It still found the
    tornadoes: 129 of 165 were in 5%+ at their hour. In the only held-out test hours (9 hours, 19 tornadoes,
    from Chantal and Isaias) it was far too low instead, 0.24 times.
  - **Why FIGS shows more CIG than practically perfect.** Over the 67 mapped cases, 25% of v4.1's 2%+
    tornado area is CIG3, against 6% for practically perfect. Practically perfect falls back to no
    hatching away from strong reports, while v4.1 hatches wherever the environment supports it, and the
    maps show v4.1's highest hour (averaged over the period, its CIG3 was 15% of the area over the first 39 cases). So the area gap does not
    show whether v4.1 overdoes CIG3; the EF2+ share inside its CIG3 (38%, 41% expected) is the better check.
  - **Practically perfect** is the reports in the period, within 25 miles, smoothed with a
    120 km Gaussian. Its CIG levels come from report intensities smoothed over 80 km, which is our own
    method and not a standard product.
  - Headers give each version's features, trees and dates in use.
  - **Fixed:** the maps drew reports below severe limits (50 kt, 1 inch) as severe, including
    in the notebook committed on 2026-12-24. Training labels and scores were never affected.
- **Practically perfect radius: 120 km for probability, 80 km for CIG.** 120 km is the usual value
  for SPC-style verification. It was chosen over radii that match the reports better because
  those are too aggressive for small events: one report peaks at about 6% with 120 km, 12% with
  80 km and 20% with 60 km, and three close together at 13-14%, 25-27% and 39%.
  - **Test:** maps built from alternate hours of reports had to predict the other hours (6- and
    12-hour periods, 2021-2025). Raw percentages had the best Brier skill at 60 km for tornado,
    60-80 km for wind and 40 km for hail. 12-hour skill x100 at 60 / 80 / 120 km: tornado
    21.0 / 19.7 / 15.8, wind 13.9 / 14.2 / 12.4, hail 23.2 / 20.7 / 16.3.
  - **At 120 km,** forecasts of 5-10% verified about 6% of the time (80 km: 3-4%), but forecasts of
    35-45% verified about 55%, so it runs low in the biggest events.
  - **CIG:** 80-100 km did best for wind and hail. Tornado CIG had no real skill at any radius with 5
    ordinary reports mixed in; with 1 or 2 it has some (see below).
  - **Ordinary reports mixed into the CIG hatching: 2 for tornado, 3 for wind and hail** (was 5 for all).
    Same alternate-hours test, 12-hour periods, 2021-2025. With 5, tornado levels were held too low: the
    EF2+ share inside CIG0-3 was 11 / 24 / 37 / 65%, against 7 / 20 / 30 / 41% expected; with 2 it is
    9 / 19 / 28 / 43%. 0.5 to 1 scored slightly better overall, but their CIG1-3 had too few EF2+.
  - **Tornado CIG hatching weighs each tornado by the area within 25 miles of its track.** Before, each
    tornado counted once, so several brief weak ones could outweigh a long violent track. (Probabilities
    already used whole tracks.) CIG3 goes from 4.6% to 6.2% of the 2%+ area, and 72 instead of 66
    of 89 EF3+ tracks are in CIG3. In the alternate-hours test a mix of 2 still fits: 9 / 18 / 26 / 42%. Using the
    strongest tornado per cell, as the training labels do, put all 89 in CIG3, and was not used: one brief
    EF3 should not set CIG3 by itself.
    For wind, 1.5 to 3 beat 5 slightly and 3 is closest to the expected levels. For hail, 2 to 5 are tied and 3
    fits slightly better. 24-hour periods and fewer reports gave the same picture.
  - **Against v4.1:** hour by hour on busy held-out Sundays, the radius whose spread of percentages
    looks most like v4.1's is about 150 km for tornado and wind and 120 km for hail.
- **"Hours with 20 or more severe reports" is loose wording.** The hours were picked by counting
  reports under older, broader rules, and the count never checked size. Of the 364 such Sunday
  hours, 126 have 20 or more severe reports by today's definition and 110 have fewer than 5.
  Labels in those hours are correct, and every version is scored on the same ones.
- **Training period:** 2020-12-07 21Z to 2026-12-22 20Z (valid times), the same as v4.0, with 3,038
  hours instead of 2,748. Calibration uses the same 415 hours as v4.0, 2020-12-19 15Z to
  2026-08-29 22Z.
- **Training finished 2026-12-24, in 35 minutes.** All 27 probability models are healthy: AUC
  0.977 to 0.990 on Saturdays, with no sign of v4.0's fault.
- **Calibration leaves out the added hours** (quiet and weak-tornado ones), as in v4.0. Overall
  skill on Saturdays is about the same either way, but the totals differ. Forecast/observed:

  | | Busy, left out | Busy, included | Added, left out | Added, included |
  |---|---:|---:|---:|---:|
  | Tornado | 0.83 | 0.80 | 1.09 | 1.02 |
  | Wind | 0.96 | 0.79 | 1.40 | 1.21 |
  | Hail | 1.00 | 0.90 | 1.30 | 1.10 |

  Including them would make wind about 20% too low on busy hours. Leaving them out means wind
  and hail run high on quiet ones.
- **Skipping unused steps does not change v4.1's forecasts.** In three test hours from three
  runs, building only its 600 features gave exactly the same grids as building all 6,560. It
  saves little for this model: about 15 seconds of preparation per forecast hour instead of 17,
  with other jobs running. Nearly all of the speedup comes from the faster tree code and
  smaller models.
- The version comparison and case maps were rerun with v4.1. The comparison no longer includes
  v1.0 or v2.

## v4.0 (2026-12-24)

**Impact: major for wind, moderate for tornado calibration, little change for hail, and held
back by a training fault.** The fault, found after release, clearly damaged 9 of the 27 hazard
models, 6 of them for tornadoes, so the scores below probably understate what its new labels and
data can do. They cover hazard probabilities only, not intensity.

**4 bug fixes:** wind labels, calibrators that stopped too early, skipped training files,
and calibration on only part of the Saturday rows.

**7 changes:** training period to 2026, newer SPC tornado database, zstd files, skipping
unused smoothing, 911 added hours, scoring every version on the same Sundays, and new commands.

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
- Training period extended from December 2023 to December 2026: 2020-12-07 21Z to
  2026-12-22 20Z (valid times), 2,748 hours. Calibration hours run from 2020-12-19 15Z to 2026-08-29 22Z.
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

- The intensity and Peak Intensity Bin models probably have far too many trees (600 per
  bin), as in every earlier version. In v4.1's tests at 300 features, that many score worse
  than guessing the average mix. On the Sundays, by a different score, v4.0's own models beat
  that guess slightly for tornado and hail intensity but not for wind or for any PIB.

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

- **Intensity models probably have too many trees.** All of these versions use 600 per bin for
  conditional intensity, and v3 for Peak Intensity Bins too. In v4.1's tests at 300 features,
  about 50 is best for tornado and hail, and 600 scores worse than guessing the average mix.
  These versions' own models were not scored this way. Planned fix in v4.1.

The training fault found in v4.0 (oversized training steps) does **not** affect them. All
171 released hazard models were checked on Saturday data: bags of the same model agree to
within 0.004 AUC, and none shows the giant steps seen in v4.0.

## v3 (2026-06-30)

**Impact: minor for skill, major for products.** Adds Peak Intensity Bins, but no
hazard's skill changes clearly from v2.1 (tornado and hail AUPRC +1% and under 1%, both
within noise).

**2 bug fixes:** PIB plot labels and incomplete report caches (both after release).

**3 changes:** PIB models, DAT labels and 494 new features.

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

**0 bug fixes, 1 change:** 6 hazard bags instead of 3.

- Retrained with 6 hazard bags instead of 3. Same features as v2.

## v2 (2026-06-21)

**Impact: minor.** No clear change from v1.1 for any hazard, despite 980 new features.

**1 bug fix:** truncated HRRR downloads.

**2 changes:** 980 new features and `augment-data`.

- 980 new features: 5 lapse-rate layers and 15 surface-boundary fields (gradients
  of 2 m temperature, 2 m dewpoint and 10 m wind), with their spatial means and
  gradients.
- New `augment-data` command to add features to an existing dataset.
- Truncated HRRR downloads are detected and fetched again.

## v1.1 (2026-06-18)

**Impact: major.** The clearest gain so far: AUPRC up 20% for wind and 9% for hail.
Tornado is up 20%, but within noise. Wind probabilities run higher, so wind Brier
skill gets worse.

**1 bug fix:** bagging weights.

**3 changes:** a full set of bags, netCDF caching and lower probability levels.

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
