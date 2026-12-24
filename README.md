# FIGS — Forecasting Intensity Guidance System

A gradient-boosted-tree severe-weather model in the style of
[nadocast](https://github.com/brianhempel/nadocast), in Python, trained on
**time-lagged HRRR** data. Predicts, per forecast hour and per ~15 km grid cell,
the probability of each hazard (tornado / wind / hail), the conditional intensity
distribution within each hazard, **and the Peak Intensity Bin (PIB)** — the most
probable peak intensity within 25 mi — then renders SPC-style probability +
Conditional Intensity Guidance (CIG) products + PIB products.

Release history is in [CHANGELOG.md](CHANGELOG.md). This page describes the current
code; the models in `Data/models` are v4.0.

## Architecture (download-optimized)

- **Deterministic features come from the main run only** (the most-recent HRRR
  cycle reaching the valid time). The other time-lagged members contribute
  **only** the reflectivity / updraft-helicity probability fields (small surface
  fields), so the heavy 3-D isobaric data is downloaded **once** per valid time,
  not per member (~4–6× less download than an ensemble-mean state).
- **Issuance-capped** member selection: at moderate leads the ensemble mixes
  18-h and 48-h HRRR cycles; at long leads it narrows to the 6-hourly 48-h cycles.
- **Memory-bounded build**: isobaric is regridded to 15 km *as it is read*
  (native cube never fully held), stored float32; the builder streams to parquet
  **part files**; worker processes recycle to release eccodes C-side memory.
- **Output post-processing**: every prediction grid is the per-cell **median of
  Gaussian smooths at 0 / 25 / 50 mi** (a robust de-speckle that keeps real maxima
  but tempers single-cell noise) before any prob/CIG/categorical product.
- **Bagging (`--bags K`, default 3)**: per band/hazard, train K hazard models each
  on **all positives + a disjoint 1/K fold of the negatives**, averaged at predict.
- **Streamed training (`--stream`, LightGBM)**: rows are binned one part file at a
  time (1 byte per value instead of 4+), so 3 bags cover every negative without
  holding the raw matrix, and calibration uses every validation row.
- **Parallel inference**: `predict` assembles the forecast hours across worker
  **processes** (`--workers`), so both the HRRR download and the feature build
  scale across cores; isobaric reads self-heal truncated concurrent fetches.

## Model outputs (per forecast hour)

`p(tor) p(wind) p(hail)` · `p(EF0..EF4+|tor)` · `p(50-55..83+kt|wind)` ·
`p(1-1.49..3.5+in|hail)` → mapped to SPC probability + CIG categorical outlooks.

Plus the **PIB subsystem**: per hazard, a 7-class distribution over the unified
**Peak Intensity Bin** scale (PIB1..PIB7 = "most probable peak intensity within
25 mi"), rendered as a probability/PIB overlap product (see below).

### What counts as a report

- **Wind:** only thunderstorm wind gust reports (IEM `TSTM WND GST`) of 50 kt or more.
  Non-thunderstorm gusts, damage-only reports and DAT wind points do not count.
- **Tornado:** SPC (SVRGIS) tracks through 2025, plus storm reports and DAT tracks.
  2026 has no SPC data yet, so those tornadoes are used in training but not scored.
- **Split by UTC weekday:** Saturday = validation, Sunday = test, the rest = training.

### Peak Intensity Bins (PIB)

A separate per-hazard multiclass model predicts the unified 1–7 peak-intensity
scale. Each hazard maps its physical intensity to the same 7 bins; bins overlap on
the source chart, so a value is assigned deterministically by each bin's **lower
bound** (ambiguous → higher/more-severe bin — apt for a *peak* target):

| PIB | tornado (mph) | wind (mph) | hail (in) |
|---|---|---|---|
| 1 | ≤95 | ≤60 | ≤1.25 |
| 2 | 85–115 | 55–70 | 1.0–1.75 |
| 3 | 100–130 | 65–80 | 1.5–2.5 |
| 4 | 120–150 | 75–90 | 2.0–3.5 |
| 5 | 140–170 | 85–100 | 2.75–4.25 |
| 6 | 155–190 | 95–115 | **3.5–5** |
| 7 | 175+ | 110+ | **5+** |

- **Label = MAX intensity within 25 mi.** Every cell's `{hazard}_pib` is the
  maximum PIB over all reports/tracks whose 25 mi neighborhood covers it.
- **Wind / tornado use rated WIND SPEED (mph), not EF.** Tornado PIB comes only
  from the **NWS DAT** damage-survey wind speed (Damage Lines `maxwind`, stamped
  along the full track path like the SVRGIS tracks).
  There is **no EF→mph table** — a tornado/wind with no DAT/measured speed counts
  for occurrence but gets no PIB. Hail PIB uses diameter; wind PIB uses the
  measured gust speed of thunderstorm gust reports.
- **DAT timing.** DAT timestamps are unreliable, so DAT is fetched per **UTC day**
  and each event is timed by association to the nearest same-day SVRGIS track / LSR
  report **within 25 mi** (unmatched DAT events are dropped).
- **Product.** `plot_pib` overlays the PIB as filled colored bands (the PIB color
  ramp, pale-yellow→magenta) inside the probability contours — no hatching.

### Probability + CIG → categorical (custom)

The probability fills use the SPC outlook colors, with a **custom low level added**
below the SPC scale (tor **1%** pastel green; wind/hail **2%** pastel brown):

| hazard | probability levels (%) |
|---|---|
| tornado | **1**, 2, 5, 10, 15, 30, 45, 60 |
| wind | **2**, 5, 15, 30, 45, 60, 75, 90 |
| hail | **2**, 5, 15, 30, 45, 60 |

The SPC-style **categorical** outlook is then looked up from the probability **and**
the cell's CIG (conditional-intensity) category — a custom extension of the official
SPC probability-to-category tables that adds a low **TSTM** row and a **CIG3**
("extreme conditional intensity") column. Cells: `TSTM`(light green) `MRGL`(green)
`SLGT`(yellow) `ENH`(orange) `MDT`(red) `HIGH`(magenta); below the lowest probability = no risk.

**Tornado**

| p(tor) | <CIG1 | CIG1 | CIG2 | CIG3 |
|---|---|---|---|---|
| 1% | TSTM | MRGL | MRGL | SLGT |
| 2% | MRGL | MRGL | SLGT | SLGT |
| 5% | SLGT | SLGT | ENH | ENH |
| 10% | SLGT | ENH | ENH | ENH |
| 15% | ENH | ENH | MDT | MDT |
| 30% | ENH | MDT | HIGH | HIGH |
| 45% | ENH | MDT | HIGH | HIGH |
| 60% | ENH | HIGH | HIGH | HIGH |

**Wind**

| p(wind) | <CIG1 | CIG1 | CIG2 | CIG3 |
|---|---|---|---|---|
| 2% | TSTM | MRGL | MRGL | SLGT |
| 5% | MRGL | MRGL | SLGT | SLGT |
| 15% | SLGT | SLGT | ENH | ENH |
| 30% | SLGT | ENH | ENH | MDT |
| 45% | ENH | ENH | MDT | HIGH |
| 60% | ENH | MDT | HIGH | HIGH |
| 75% | ENH | MDT | HIGH | HIGH |
| 90% | ENH | MDT | HIGH | HIGH |

**Hail**

| p(hail) | <CIG1 | CIG1 | CIG2 | CIG3 |
|---|---|---|---|---|
| 2% | TSTM | MRGL | MRGL | SLGT |
| 5% | MRGL | MRGL | SLGT | SLGT |
| 15% | SLGT | SLGT | ENH | ENH |
| 30% | SLGT | ENH | ENH | MDT |
| 45% | ENH | ENH | MDT | HIGH |
| 60% | ENH | MDT | MDT | HIGH |

## Input parameters (per forecast hour)

≈6,600 features (incl. static terrain). Most are **spatially smoothed**: the key
fields are averaged at 25/50/100 mi and given forward/leftward/straddling gradients,
in two tiers, so the model sees neighborhood context (not just noisy point values).
`--temporal` adds previous/following-hour copies (~3×).

**Tier 1 — non-motion scalars** (means + gradients vs **all 5** storm motions;
48 cols each, ~70 fields → ~3,400):

| Group | # fields | Description |
|---|---:|---|
| Thermo | 14 | SBCAPE/CIN + 0–90/0–180 mb partials, MLCAPE/CIN (100 mb parcel) + 0–90/0–180 partials, DCAPE, PWAT |
| Kinematics | 13 | div / conv / abs-vort @ 925/850/500/250 mb + differential divergence (250−850) |
| TMP/DPT at levels | 8 | T and Td interpolated to 925/850/500/250 mb |
| Lapse rates | 5 | −dT/dz (K/km) over 0–500 m, 500–1000 m, 1–3 km, 3–6 km (SR-wind layers) + 6–9 km |
| Surface boundaries | 15 | gradients flagging boundaries (outflow/front/dryline) for deviant supercells: signed ∂/∂x,∂/∂y + magnitude of 2 m T & 2 m Td; the four 10 m wind-vector gradient components (∂u/∂x,∂u/∂y,∂v/∂x,∂v/∂y); 10 m convergence, vorticity, stretching/shearing/total deformation |
| Ensemble probability | 15 | REFC ≥{10,20,30,40,50}, REFD ≥{30,40,50}, UH 0–3 km ≥{25,75,150}, UH 2–5 km ≥{25,75,150,300} — fraction of members exceeding |
| Static terrain | 10 | elevation, slope, signed E/N slope components (`elev_gradx`/`elev_grady`), aspect sin/cos, + ruggedness texture (TPI, TRI, elevation-std, slope-std over 25 mi) — from SRTM, regridded + cached once |

**Tier 2 — motion-relative scalars** (means + gradients in their **own** frame
only; 12 cols each, ~190 fields → ~2,280):

| Group | # fields | Description |
|---|---:|---|
| SR scalars | 80 | SRH, SR-wind speed, streamwise vorticity, streamwise fraction × 5 motions × 4 layers (0–500 m, 500–1000 m, 1–3 km, 3–6 km) |
| Rotated hodograph winds | 110 | storm-relative (u,v) at 11 AGL heights, rotated into each of the 5 motion frames |

**Raw point fields** (~400, unsmoothed): fine TMP/DPT/T−Td/VVEL profiles (16
surface-relative levels: 25 mb ≤150, 50 mb ≤500, 100 mb above), SR-wind vector
components, motion vectors (u/v/spd of the 5 motions), mandatory-level HGT
(925→100 mb), surface scalars (2 m T/Td + rotated 10 m wind, SOILW, TSOIL, PWAT,
cloud, precip type, RELV 0–1/0–2 km), the T/Td-at-level point values, and the
**theoretical solar irradiance** (4 fields: clamped cos-zenith, solar elevation
angle, TOA + Haurwitz clear-sky GHI). The solar fields are computed analytically
from grid lat/lon + the valid date/time (vectorized NOAA solar geometry, no HRRR
input), giving the model a day/night + diurnal + seasonal + sun-angle prior it
can't reconstruct from the instantaneous fields — *without* telling it the clock
time or location.

5 storm motions = Bunkers RM/LM, 0–6 km mean wind, Corfidi up/downshear. The
fetched isobaric set is **19 fixed levels** (1000→100 mb, 25/50/100 mb spacing;
650/550/450/250/150 dropped for storage — features "at" those are interpolated).

## Running it

```bash
conda activate met

# 1. Build the training matrix from severe-report hours (deterministic-from-main
#    ensemble; one sample per lead band per severe hour). Streams to part files
#    under Data/processed/<name>_parts/.  Env knobs control storage/memory/speed.
FIGS_MEMBER_WORKERS=6 FIGS_MAX_TASKS_PER_CHILD=16 \
python -m figs.cli build-data \
  --start 2020-12-02 --end 2023-12-31 --out Data/processed/figs_2020_2023.parquet \
  --members 6 --bands 6,12,18,24,30,36,42,48 \
  --min-reports 10 --workers 8 --flush-every 10 --min-free-gb 660

# 1b. (optional) Add NEW feature families to an EXISTING matrix without rebuilding.
#     Reuses the local GRIB cache (cache-only, no re-download, no remote file checks)
#     and recomputes ONLY the new columns from the main member — existing columns are
#     left untouched. Re-run training afterward to pick them up.
python -m figs.cli augment-data --parquet Data/processed/figs_2020_2023.parquet --workers 8

# 1c. (optional) After changing the report rules, rewrite the labels into a NEW dataset
#     (features are copied unchanged, no GRIB needed).
python -m figs.cli relabel-data --parquet Data/processed/figs_v3.parquet \
  --out Data/processed/figs_v4.parquet --workers 4

# 1d. (optional) Build an exact list of valid hours (CSV with a valid_time column)
#     into an existing dataset.
python -m figs.cli build-data --hours-file Data/processed/figs_v4_extra_hours.csv \
  --out Data/processed/figs_v4.parquet --bands 6,12,18 --workers 8 --resume

# 2. Train lead-banded hazard + conditional-intensity + PIB models + calibrators
#    (this is the v4.0 configuration; add --resume to continue an interrupted run).
python -m figs.cli train --stream --parquet Data/processed/figs_v4.parquet \
  --models Data/models_v4 --hour-weights Data/processed/figs_v4_extra_hours.csv \
  --calib-skip-hours Data/processed/figs_v4_extra_hours.csv \
  --backend lightgbm --calibrator logistic --bags 3 \
  --depth 6 --num-leaves 48 --min-child-samples 300 --min-child-weight 20 \
  --colsample 0.5 --reg-lambda 5 --max-bin 63 --trees 600 --lr 0.04

# 2b. Score every version on the same held-out Sundays (only new scores are computed),
#     then run notebooks/06_version_comparison.ipynb for the plots.
python -m figs.model.compare

# 3. Forecast a HRRR cycle -> netCDF + SPC-style plots/animations + cumulative daily.
#    Forecast hours are downloaded + computed across worker processes.
python -m figs.cli predict --run 2024-05-21T12 --fmax 36 --workers 4
#    --nc PATH  custom netCDF path   |   --no-plots  netCDF only

# Analysis notebooks (run with the met kernel):
#   notebooks/01_case_analysis  02_training_progress  03_feature_dependence
#   04_csi_accuracy  05_report_database  06_version_comparison
#   07_case_maps (versions vs. observed reports on past cases; reads saved predictions
#   from Data/products/<version>/, and RUN_MISSING = True makes the missing ones)
```

### build-data flags & env vars

| flag / env | default | effect |
|---|---|---|
| `--members N` | 6 | time-lagged ensemble members (probability fields) |
| `--bands h1,h2,…` | 6,12,18,24,30,36,42,48 | one sample per lead hour, per severe hour |
| `--min-reports N` | 1 | only build hours with ≥ N severe reports |
| `--hours-file CSV` | — | build exactly these valid hours instead of `--start`/`--end` |
| `--resume` | off | keep existing part files and build only the missing samples |
| `--workers N` | 1 | samples built concurrently (separate processes) |
| `--flush-every N` | 25 | write a parquet part-file every N samples |
| `--min-free-gb N` | 50 | hard-stop (+checkpoint) when free disk drops below |
| `--temporal` | off | add previous/following-hour fields (~3× size) |

### augment-data flags

Adds the lapse-rate + surface-boundary feature columns (Tier-1; ~980 columns with
their spatial expansion) to an existing parquet **in place**, recomputing only those
from the cached GRIB. Idempotent (re-running overwrites the same columns).

| flag | default | effect |
|---|---|---|
| `--parquet PATH` | — | existing dataset (parquet file or `_parts` dir) |
| `--members N` | 6 | ensemble members used to pick the main member (matches build) |
| `--workers N` | 1 | (valid_time, fxx) samples computed concurrently (separate processes) |
| `--temporal` | off | also add `_prev`/`_next` variants — **must match how the parquet was built** |
| `FIGS_MEMBER_WORKERS` | 6 | concurrent member downloads within a sample |
| `FIGS_MAX_TASKS_PER_CHILD` | 16 | recycle a worker after N samples (caps eccodes memory) |

### train flags

| flag | default | effect |
|---|---|---|
| `--backend` | mlx | `lightgbm` (fast multithreaded CPU, native sample weights) or `mlx` |
| `--calibrator` | logistic | probability calibrator (`logistic` robust to sparse bins; `isotonic`) |
| `--bags N` | 3 | bagging: N hazard models/band, each all-positives + a disjoint 1/N negative fold, averaged |
| `--stream` | off | LightGBM only: bin the data part by part so few bags can use every negative |
| `--hour-weights CSV` | — | with `--stream`: extra weight for hours that stand in for many similar ones (capped at 25) |
| `--calib-skip-hours CSV` | — | with `--stream`: hours (`valid_time` column) to leave out of calibration |
| `--us-only` | off | with `--stream`: train and calibrate on US cells only, where storm reports exist (for v4.1) |
| `--resume` | off | with `--stream`: keep the models already in `--models` and train the rest |
| `--features JSON` | all | train on a feature list written by `select-features` |
| `--max-rows-per-band N` | none | cap a band's (per-bag) TRAIN rows; with `--stream` it thins only negatives, without it whole files are skipped |
| `--val-rows N` | 1,000,000 | cap validation rows (ignored with `--stream`, which uses them all) |
| `--max-bin N` | 255 | LightGBM feature bins; lower (63/127) cuts histogram RAM at wide feature counts |
| `--num-leaves N` | 2^depth | leaves/tree; set below the ceiling to regularize |
| `--min-child-samples` / `--min-child-weight` | 20 / 1.0 | min rows / min sum-hessian per leaf (raise for rare classes) |
| `--max-delta-step` | 1 | LightGBM hazard models: caps each leaf's step so rare-event models do not overshoot (0 = no cap). Training stops with an error if a model still overshoots |
| `--colsample` / `--subsample` / `--reg-lambda` | 0.7 / 0.7 / 1.0 | per-tree feature & row fractions, L2 |
| `--trees` / `--depth` / `--lr` | 300 / 6 / 0.05 | boosting rounds, max depth, learning rate |

Without `--stream`, LightGBM needs ~2.5× the feature matrix transiently (≈26 KB/row at
6,560 features), so `--max-rows-per-band` is the RAM dial. With it, 2.1M rows per bag
fit on a 64 GB Mac.

### predict flags

| flag | default | effect |
|---|---|---|
| `--fmax N` | 36 | forecast through hour N |
| `--workers N` | 4 | forecast hours assembled/predicted concurrently (own process each) |
| `--members N` | 6 | time-lagged ensemble members |
| `--temporal` | off | include prev/next-hour fields (must match training) |
| `--no-plots` | off | write only the netCDF |

**Sizing:** deterministic-from-main makes each sample ~100 MB (coarse). 2 TB
holds ~20k samples; `samples = severe_hours × bands`. Download time ≈ total ÷
bandwidth; gigabit + `--workers ≈ cores` is CPU-bound at ~`cores` parallel
feature computes. The `--min-free-gb` guard makes overruns safe.

## Status

| Milestone | State |
|---|---|
| M1 grid + HRRR store | ✅ done |
| M2 report DB + labels (SVRGIS EF + tornado **tracks**; UNK-wind & EFU-tor dropped) | ✅ done |
| M3 feature engine (validated vs MetPy) | ✅ done |
| M4 issuance-capped time-lagged ensemble | ✅ done |
| M5 real fetch + dataset builder + mlx-boosting GBDT | ✅ done |
| M6 lead-banded training (LightGBM, bagging, regularization) + calibration + band-aware all-band predict | ✅ done |
| M7 products: SPC plots/animations, cumulative daily, netCDF, CIG mapping (hatched, outlined), smooth-median postprocess, IEM SPC-outlook vector contours (legacy SIGN + 2026 CIG tiers) | ✅ done |
| M8 full 2020–2023 build → train → backtest | ✅ done (v3) |
| M9 v4.0: thunderstorm-only wind labels, data through 2026, all EF2+ hours | ✅ released 2026-12-24 |

Validation (vs MetPy, single column): Bunkers RM/LM, per-layer SRH (exact for
same motion), SBCAPE/MLCAPE within ~7%, DCAPE within ~25% (wet-bulb-seeded
descent). mlx-boosting verified for binary + multiclass.

## Environment

Conda env `met` (Python 3.14). Installed: numpy, scipy, pandas, xarray,
matplotlib, cartopy, metpy, requests, pyarrow, mlx, **mlx-boosting**,
**herbie-data**, **cfgrib**, **eccodes**.

> `data/grid.py` implements the spherical Lambert Conformal transform directly in
> NumPy (no pyproj dependency — PROJ resolution is fragile in this conda env).

## References reused
`Reference-ReportDB` (IEM LSR + SPC + SVRGIS report DB & tornado tracks),
`Reference-SWIPR` (events/labels parquet pattern). HRRR via the NOAA
`noaa-hrrr-bdp-pds` S3 bucket.
