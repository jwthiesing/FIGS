# FIGS — Forecasting Intensity Guidance System

FIGS turns **time-lagged HRRR** forecasts into severe-weather guidance. For each forecast
hour and each ~15 km grid cell it predicts, within 25 miles:

- the **probability** of a tornado, severe wind and severe hail;
- the **conditional intensity** of each, if it happens (EF rating, gust speed, hail size);
- the **Peak Intensity Bin (PIB)**, the most probable peak intensity on a shared 1-7 scale.

These become SPC-style probability, Conditional Intensity Guidance (CIG) and categorical
maps. The models are gradient-boosted trees (LightGBM), in the style of
[nadocast](https://github.com/brianhempel/nadocast).

| | |
|---|---|
| **Current release** | v4.1 (2026-12-24), in `Data/models` |
| **Release history and test results** | [CHANGELOG.md](CHANGELOG.md) |
| **Wildfire sibling** | [FIGS-W](figs_w/README.md) |

FIGS is experimental and is not an official forecast.

**Contents:** [Quick start](#quick-start) · [How it works](#how-it-works) ·
[Outputs](#model-outputs-per-forecast-hour) · [Skill](#skill) · [Known problems](#known-problems-in-v41) ·
[Features](#features) · [Data and training](#data-and-training) · [Commands](#command-reference) ·
[Notebooks](#notebooks) · [Repository layout](#repository-layout) · [Environment](#environment)

## Quick start

```bash
conda activate met
pip install -r requirements.txt

# Forecast hours 1-18 of a HRRR cycle (UTC): writes a netCDF, then SPC-style maps
python -m figs.cli predict --run 2024-05-21T12 --fmax 18 --workers 8
```

The HRRR files it needs are downloaded from the public NOAA S3 bucket and cached in
`Data/hrrr`. Running the same cycle again loads the saved netCDF. For an interactive version
with maps, SPC outlooks and storm reports, use `notebooks/01_case_analysis.ipynb`.

**Lead times:** the models are trained on forecast hours 1-18. Later hours run, but they are
outside what the models have seen. `--fmax` defaults to 36, so set it to 18.

**Speed:** on an 18-core Mac with 8 workers and files already downloaded, v4.1 runs a 12-hour
forecast in 43 seconds. v4.0's 6,560 features take longer and have not been timed. Install `numba`: without it,
forecasts still work but the models run several times slower.

## How it works

1. **Collect the runs.** The newest HRRR run that reaches a valid time supplies the full 3-D
   state. Up to five older runs add only their reflectivity and updraft helicity, which
   become ensemble probabilities. The heavy pressure-level data is downloaded once per valid
   time, not once per run.
2. **Regrid** to the 211 x 359 FIGS grid (15 km) and calculate the [features](#features).
   Forecasts skip any calculation, and some HRRR fields, that the model does not use.
3. **Run the models.** There is a set for each lead band (hours 1-6, 7-12 and 13-18), and
   every forecast hour averages all three sets. In each, the probability model is an average
   of 3 bags, then calibrated. `figs/model/trees.py` evaluates the trees in a cache-friendly
   order, with output identical to LightGBM's.
4. **Smooth.** Each output map is the median of the raw map and its 25- and 50-mile Gaussian
   smooths, which removes single-cell noise but keeps real maxima.
5. **Make products:** probability and CIG maps, PIB maps, categorical outlooks, animations
   and a netCDF.

## Model outputs (per forecast hour)

| Model | Output | How many (v4.1) |
|---|---|---|
| Probability | `p(tor)`, `p(wind)`, `p(hail)` | 27: 3 hazards x 3 lead bands x 3 bags |
| Conditional intensity | tornado EF0 to EF4+; wind 50-55 to 83+ kt; hail 1-1.49 to 3.5+ in | 9: 3 hazards x 3 lead bands |
| Peak Intensity Bin | PIB1 to PIB7 | 9: 3 hazards x 3 lead bands |

### What counts as a report

- **Wind:** thunderstorm wind gust reports (IEM `TSTM WND GST`) of 50 kt or more.
  Non-thunderstorm gusts, damage-only reports and damage survey (DAT) wind points do not count.
- **Hail:** reports of 1 inch or more.
- **Tornado:** SPC (SVRGIS) tracks through 2025. 2026 has no SPC data yet, so it uses storm
  reports and DAT tracks, for training only and not for scoring.
- A cell counts as an event if a report falls within 25 miles and 30 minutes of the hour.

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

### Probability and CIG to categorical (custom)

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

## Skill

Scores on held-out Sundays, US grid cells, hours picked for having 20 or more reports. Higher is
better for AUPRC and Brier skill; forecast/observed should be near 1.

| | AUPRC, v3 | AUPRC, v4.0 | AUPRC, v4.1 | Brier skill, v3 | Brier skill, v4.0 | Brier skill, v4.1 | Forecast/observed, v4.0 | Forecast/observed, v4.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tornado | 0.069 | 0.074 | 0.087 | 0.002 | 0.042 | 0.048 | 1.06 | 1.19 |
| Wind | 0.041 | 0.133 | 0.154 | -0.122 | 0.079 | 0.090 | 0.82 | 0.86 |
| Hail | 0.136 | 0.138 | 0.152 | 0.085 | 0.084 | 0.092 | 0.91 | 0.99 |

v4.1 clearly beats v4.0 for wind and hail; its tornado gain is just within noise. v3 trained on a
broader definition of severe wind than the one scored here.

v4.1's conditional intensity levels also verify better than v3's. Reports inside its hail areas
were significant about as often as each CIG level implies, and its wind areas are right on
average but almost all CIG1.

The table covers the probabilities only. `notebooks/06_version_comparison.ipynb` compares v1.1, v2.1,
v3 (as released and recalibrated), v4.0 and v4.1 with confidence intervals; see also the [changelog](CHANGELOG.md).

## Known problems in v4.1

Details are in the [changelog](CHANGELOG.md), along with the known problems of older versions.

- **Wind intensity has no useful skill.** Wind CIG and PIB show close to the average mix
  everywhere, so nearly every wind area is CIG1.
- **Quiet hours run high.** On held-out hours with few reports, probabilities total 1.6 to 1.9
  times what was observed.
- **Tornado probabilities run about 19% high** on busy hours, and wind about 14% low.
- **Tornado and hail run high near borders and coasts:** about 2.0 and 1.4 times observed within
  100 km of the US edge.
- **Tornado CIG is uncertain.** CIG1 and CIG3 areas may be a level too high, but there are too few
  rated tornadoes to be sure.

## Features

The code can calculate 6,560 features from 440 fields, and v3 and v4.0 use all of them. v4.1
uses 600 for the probability models, and 150 of those for conditional intensity and PIB.
They are all [listed below](#features-in-v41).

Most fields are also averaged over 25, 50 and 100 miles, with gradients forward of, left of and
straddling a storm motion, so the models see the surroundings and not only a point value.

| Group | Fields | Columns each | Features |
|---|---:|---:|---:|
| General fields: value, 3 means, gradients along all 5 storm motions | 80 | 49 | 3,920 |
| Storm-relative fields: value, 3 means, gradients along their own motion | 190 | 13 | 2,470 |
| Point values only | 170 | 1 | 170 |

The 5 storm motions are Bunkers right and left, the 0-6 km mean wind, and Corfidi upshear and
downshear. (v4.1 drops both Corfidi motions, which tests showed were redundant.)

**General fields**

| Group | Fields | Description |
|---|---:|---|
| Thermodynamics | 14 | SBCAPE/CIN and MLCAPE/CIN (100 mb parcel) with 0-90 and 0-180 mb partials, DCAPE, PWAT |
| Kinematics | 13 | divergence, convergence and absolute vorticity at 925/850/500/250 mb; 250 minus 850 mb divergence |
| Temperature and dewpoint | 8 | at 925/850/500/250 mb |
| Lapse rates | 5 | 0-500 m, 500-1000 m, 1-3 km, 3-6 km and 6-9 km |
| Surface boundaries | 15 | gradients of 2 m temperature, 2 m dewpoint and 10 m wind; 10 m convergence, vorticity and deformation |
| Ensemble probability | 15 | share of members with REFC >= 10 to 50 dBZ, REFD >= 30 to 50 dBZ, UH 0-3 km >= 25 to 150, UH 2-5 km >= 25 to 300 |
| Terrain | 10 | elevation, slope, aspect and roughness, from SRTM |

**Storm-relative fields** (for each of the 5 motions)

| Group | Fields | Description |
|---|---:|---|
| Layer values | 80 | SRH, storm-relative wind speed, streamwise vorticity and streamwise fraction in 4 layers (0-500 m, 500-1000 m, 1-3 km, 3-6 km) |
| Hodograph | 110 | storm-relative wind at 11 heights, rotated into the motion's frame |

**Point values:** temperature, dewpoint, dewpoint depression and vertical velocity profiles;
storm-relative wind components; the motion vectors; heights from 925 to 100 mb; surface
temperature, dewpoint, wind, soil, cloud, precipitation type and low-level vorticity; and four
solar fields calculated from date, time and location (sun angle and clear-sky sunlight).

Pressure-level data is fetched at 19 levels from 1000 to 100 mb. Others, such as 250 mb, are
interpolated.

`build-data --temporal` can add copies from the hour before and after (about 3x the size). No
released version uses it.

<!-- v4.1 features: start -->
### Features in v4.1

All 600 features the probability models use. The 150 also used for conditional intensity (CIG)
and PIB are in **bold**. The same names are in `Data/models/feature_cols.json`.

| Group | Probability | CIG and PIB |
|---|---:|---:|
| Storm-relative, Bunkers right | 61 | 7 |
| Storm-relative, Bunkers left | 67 | 12 |
| Storm-relative, 0-6 km mean wind | 51 | 11 |
| CAPE, CIN, DCAPE and PWAT | 93 | 19 |
| Lapse rates | 44 | 13 |
| Temperature and dewpoint aloft | 69 | 17 |
| Divergence and vorticity aloft | 32 | 11 |
| Surface boundaries | 37 | 8 |
| Ensemble probability | 44 | 28 |
| Terrain | 59 | 6 |
| Other single values | 43 | 18 |
| **Total** | **600** | **150** |

**How to read the lists.** Each row is one field, by its name in the code.

- **Point:** the value at the grid cell. **Averages:** its mean within 25, 50 or 100 miles.
- **Gradients:** change in that average along a storm motion: Bunkers right (RM), Bunkers left (LM)
  or the 0-6 km mean wind (MW). F is forward of the motion, L is left of it, S straddles it.
- Example: `dcape` with "100 mi LM: F" is `dcape_mean100_bunkers_lm_forward`.
- **Storm-relative:** `u` and `v` are the storm-relative wind along and left of the motion, at that
  height in meters. `srw_spd` is storm-relative wind speed, `swv` streamwise vorticity and `swfrac`
  the streamwise fraction.
- **CAPE and CIN:** `0_90` and `0_180` are the partial values over that depth in mb. Names starting
  with `hrrr_` are HRRR's own values; FIGS calculates the rest.
- **Ensemble:** `prob_uh25_ge75` is the share of members with 2-5 km updraft helicity of 75 or more.
- **Surface boundaries and terrain:** `gradx` and `grady` are the east and north gradients, `gradmag`
  the magnitude, and `_std` how rough the terrain is nearby.
- **Other:** `tmp_d` and `tdspread_d` are temperature and dewpoint depression that many mb above
  the ground, `hgt` is pressure-level height, `motion` the storm motion itself, and `_rot` the 10 m
  wind along that motion.

<details>
<summary>Storm-relative, Bunkers right: 61 features, 7 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `bunkers_rm_0_500m_srh` |  | 100 |  |
| `bunkers_rm_0_500m_srw_spd` |  | 100 |  |
| `bunkers_rm_0_500m_swfrac` |  | 100 |  |
| `bunkers_rm_0_500m_swv` |  |  | 100 mi RM: L |
| `bunkers_rm_1_3km_srh` |  | 100 | 100 mi RM: F L S |
| `bunkers_rm_1_3km_srw_spd` |  | 100 | 100 mi RM: S |
| `bunkers_rm_1_3km_swfrac` |  | 50, **100** | 100 mi RM: F L S |
| `bunkers_rm_1_3km_swv` |  | 100 |  |
| `bunkers_rm_3_6km_srw_spd` |  | 50, **100** | 100 mi RM: L |
| `bunkers_rm_3_6km_swfrac` |  | 100 | 100 mi RM: F L |
| `bunkers_rm_3_6km_swv` |  |  | 100 mi RM: L |
| `bunkers_rm_500_1000m_srw_spd` |  | 100 | 100 mi RM: F |
| `bunkers_rm_500_1000m_swfrac` |  | 100 | 100 mi RM: F L |
| `bunkers_rm_500_1000m_swv` |  |  | 100 mi RM: F S |
| `bunkers_rm_u0` |  | 100 |  |
| `bunkers_rm_u250` |  | 100 |  |
| `bunkers_rm_u1500` |  | 100 |  |
| `bunkers_rm_u2000` |  | 50, 100 |  |
| `bunkers_rm_u3000` |  | 50, **100** | 100 mi RM: F L |
| `bunkers_rm_u4000` |  | 50, **100** |  |
| `bunkers_rm_u5000` |  | **50**, **100** | 100 mi RM: L |
| `bunkers_rm_u6000` |  | 50, **100** | 100 mi RM: F L |
| `bunkers_rm_v0` |  | 100 |  |
| `bunkers_rm_v250` |  | 100 |  |
| `bunkers_rm_v1500` |  | 100 |  |
| `bunkers_rm_v2000` |  | 50, 100 | 100 mi RM: F L S |
| `bunkers_rm_v3000` |  | 100 | 100 mi RM: F |
| `bunkers_rm_v4000` |  | 100 | 100 mi RM: F |
| `bunkers_rm_v6000` |  | 100 |  |

</details>

<details>
<summary>Storm-relative, Bunkers left: 67 features, 12 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `bunkers_lm_0_500m_srw_spd` |  | **50**, **100** |  |
| `bunkers_lm_0_500m_swfrac` |  | 100 | 100 mi LM: F |
| `bunkers_lm_1_3km_srh` |  | 100 | 100 mi LM: F |
| `bunkers_lm_1_3km_swfrac` |  | 50, **100** | 100 mi LM: F L |
| `bunkers_lm_1_3km_swv` |  | 100 | 100 mi LM: F L |
| `bunkers_lm_3_6km_srh` |  | 100 | 100 mi LM: F L |
| `bunkers_lm_3_6km_srw_spd` |  | 100 | 100 mi LM: F |
| `bunkers_lm_3_6km_swfrac` |  | **100** | 100 mi LM: F L |
| `bunkers_lm_3_6km_swv` |  | 100 | 100 mi LM: F L |
| `bunkers_lm_500_1000m_srh` |  |  | 100 mi LM: L |
| `bunkers_lm_500_1000m_srw_spd` |  | **50**, **100** |  |
| `bunkers_lm_500_1000m_swfrac` |  | **100** | 100 mi LM: F L S |
| `bunkers_lm_u0` |  | 25, **50**, **100** | 100 mi LM: F L |
| `bunkers_lm_u250` |  | 100 |  |
| `bunkers_lm_u500` |  | 100 |  |
| `bunkers_lm_u750` |  | 100 |  |
| `bunkers_lm_u1000` |  | 100 |  |
| `bunkers_lm_u1500` |  | 100 |  |
| `bunkers_lm_u2000` |  | **100** | 100 mi LM: F L |
| `bunkers_lm_u3000` |  | 100 | 100 mi LM: L |
| `bunkers_lm_u4000` |  |  | 100 mi LM: L |
| `bunkers_lm_u6000` |  |  | 100 mi LM: L |
| `bunkers_lm_v0` |  | 100 | 100 mi LM: L |
| `bunkers_lm_v750` |  |  | 100 mi LM: L |
| `bunkers_lm_v1500` |  | 100 |  |
| `bunkers_lm_v2000` |  | 100 |  |
| `bunkers_lm_v3000` |  | 100 | 100 mi LM: F L |
| `bunkers_lm_v4000` |  | 50, 100 | 100 mi LM: F L |
| `bunkers_lm_v5000` |  | 50, **100** | 100 mi LM: F |
| `bunkers_lm_v6000` |  | 50, **100** | 100 mi LM: F L |

</details>

<details>
<summary>Storm-relative, 0-6 km mean wind: 51 features, 11 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `mean_0_6km_0_500m_srw_spd` |  | **50**, **100** |  |
| `mean_0_6km_1_3km_srh` |  | **100** | 100 mi MW: L S |
| `mean_0_6km_1_3km_srw_spd` |  | 50, **100** | 100 mi MW: F L |
| `mean_0_6km_1_3km_swfrac` |  | 100 | 100 mi MW: F L |
| `mean_0_6km_1_3km_swv` |  | **100** | 100 mi MW: F |
| `mean_0_6km_3_6km_srh` |  | 100 | 100 mi MW: F L |
| `mean_0_6km_3_6km_srw_spd` |  | **100** |  |
| `mean_0_6km_3_6km_swfrac` |  | 100 | 100 mi MW: F L S |
| `mean_0_6km_3_6km_swv` |  | 100 | 100 mi MW: F L |
| `mean_0_6km_500_1000m_srh` |  |  | 100 mi MW: F |
| `mean_0_6km_500_1000m_srw_spd` |  | 50, **100** |  |
| `mean_0_6km_500_1000m_swfrac` |  |  | 100 mi MW: L |
| `mean_0_6km_500_1000m_swv` |  |  | 100 mi MW: L |
| `mean_0_6km_u0` |  | **100** | 100 mi MW: F L |
| `mean_0_6km_u2000` |  | 100 | 100 mi MW: L |
| `mean_0_6km_u3000` |  | 50, 100 | 100 mi MW: F **L** |
| `mean_0_6km_u4000` |  |  | 100 mi MW: F S |
| `mean_0_6km_u6000` |  |  | 100 mi MW: L |
| `mean_0_6km_v0` |  |  | 100 mi MW: L |
| `mean_0_6km_v2000` |  | **50**, **100** | 100 mi MW: L |
| `mean_0_6km_v3000` |  | 100 | 100 mi MW: F L |
| `mean_0_6km_v6000` |  | 50, 100 |  |

</details>

<details>
<summary>CAPE, CIN, DCAPE and PWAT: 93 features, 19 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `dcape` |  | 25, **50**, **100** | 100 mi RM: L, LM: F L, MW: **L** S |
| `hrrr_mlcape90` | **yes** |  |  |
| `hrrr_mlcape180` | **yes** |  |  |
| `hrrr_sbcape` | yes |  |  |
| `mlcape` | yes | **25**, **50**, **100** | 50 mi LM: L, MW: L; 100 mi RM: F L, LM: F **L**, MW: F L |
| `mlcape_0_90` |  | 50, **100** | 100 mi LM: F |
| `mlcape_0_180` |  | 25, 50, **100** | 100 mi LM: F, MW: F |
| `mlcin` |  |  | 100 mi LM: F L, MW: F |
| `mlcin_0_90` |  | **100** | 100 mi RM: L, LM: F, MW: F L |
| `mlcin_0_180` |  | 25, **50**, **100** | 100 mi RM: L, MW: F L |
| `pwat` |  | 25, 50, 100 | 100 mi RM: L, LM: F |
| `sbcape` | yes | **25**, **50**, **100** | 100 mi RM: L, LM: L, MW: L |
| `sbcape_0_90` |  | 100 | 100 mi RM: F L S, LM: F L, MW: F L S |
| `sbcape_0_180` |  | 50, **100** | 100 mi RM: F L, LM: F S, MW: F L |
| `sbcin` |  | **100** | 100 mi RM: L, LM: F L S, MW: F L S |
| `sbcin_0_90` |  | 100 | 100 mi RM: F L, LM: L, MW: F L S |
| `sbcin_0_180` |  | 50, 100 | 100 mi LM: F L |

</details>

<details>
<summary>Lapse rates: 44 features, 13 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `lapse_0_500m` |  | 50, 100 | 100 mi RM: F, LM: L |
| `lapse_1_3km` | **yes** | **25**, **50**, **100** | 50 mi MW: F; 100 mi RM: F S, LM: **F** L S, MW: **F** |
| `lapse_3_6km` | **yes** | **25**, **50**, **100** | 50 mi MW: F; 100 mi RM: F L, LM: F L S, MW: F L |
| `lapse_6_9km` |  | 25, **50**, **100** | 100 mi RM: F L S, LM: F L, MW: F L S |
| `lapse_500_1000m` |  | 50, **100** | 100 mi RM: L, LM: F L, MW: F |

</details>

<details>
<summary>Temperature and dewpoint aloft: 69 features, 17 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `dpt_250mb` |  | 50, **100** | 100 mi RM: F L S, LM: F L, MW: F L S |
| `dpt_500mb` |  | **50**, **100** | 100 mi RM: F L S, LM: F L, MW: F L |
| `dpt_850mb` |  | 50, 100 | 50 mi RM: F; 100 mi RM: F L, LM: L, MW: F L |
| `dpt_925mb` |  | 25, **50**, 100 | 50 mi MW: F; 100 mi LM: F, MW: F |
| `tmp_250mb` | yes | 25, **50**, **100** | 100 mi RM: **F** L S, LM: F L, MW: F L S |
| `tmp_500mb` | yes | **25**, **50**, **100** | 100 mi RM: F L, LM: F, MW: F L |
| `tmp_850mb` | **yes** | 25, **50**, **100** | 100 mi RM: F L, LM: F, MW: **F** |
| `tmp_925mb` | yes | **25**, **50**, **100** | 100 mi RM: L, LM: L, MW: F |

</details>

<details>
<summary>Divergence and vorticity aloft: 32 features, 11 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `diffdiv_250_850` |  | **50**, **100** |  |
| `mb250_absvort` |  | **100** | 100 mi RM: L, LM: F L, MW: F L |
| `mb250_conv` |  | **100** | 100 mi LM: L |
| `mb250_div` |  | 50, 100 |  |
| `mb500_absvort` |  | 100 | 100 mi RM: L, LM: F L, MW: F L |
| `mb500_conv` |  | **100** |  |
| `mb500_div` |  | 100 |  |
| `mb850_absvort` |  | 100 | 100 mi LM: L, MW: F |
| `mb850_conv` |  | **100** |  |
| `mb850_div` |  | 100 |  |
| `mb925_absvort` |  | 50, **100** |  |
| `mb925_conv` |  | **50**, **100** | 100 mi MW: F |
| `mb925_div` |  | **50**, **100** |  |

</details>

<details>
<summary>Surface boundaries: 37 features, 8 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `bnd_conv10` |  | **50**, **100** |  |
| `bnd_def10` |  | 25, **50**, **100** | 100 mi RM: F, LM: L, MW: L |
| `bnd_t2m_gradmag` |  | 50, **100** | 100 mi RM: F, LM: F L, MW: F |
| `bnd_t2m_gradx` |  | 100 | 100 mi LM: L, MW: F |
| `bnd_t2m_grady` |  | 100 |  |
| `bnd_td2m_gradmag` |  | 50, **100** | 100 mi LM: F L, MW: F L |
| `bnd_td2m_gradx` |  | 100 | 100 mi RM: L, LM: **F**, MW: **F** |
| `bnd_td2m_grady` |  | 100 | 100 mi LM: F L, MW: F |
| `bnd_u10_grady` |  | 100 |  |
| `bnd_v10_gradx` |  |  | 100 mi MW: L |
| `bnd_v10_grady` |  | 100 |  |
| `bnd_vort10` |  | 50, 100 |  |

</details>

<details>
<summary>Ensemble probability: 44 features, 28 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `prob_refc_ge10` |  | 50, **100** | 50 mi MW: F |
| `prob_refc_ge20` |  | **100** |  |
| `prob_refc_ge30` |  | **50**, **100** |  |
| `prob_refc_ge40` |  | **50**, **100** |  |
| `prob_refc_ge50` |  | 25, **50**, **100** |  |
| `prob_refd_ge30` |  | **50**, **100** |  |
| `prob_refd_ge40` |  | **50**, **100** |  |
| `prob_refd_ge50` |  | **50**, **100** |  |
| `prob_uh03_ge25` |  | **50**, **100** | 100 mi RM: L, LM: **L**, MW: L |
| `prob_uh03_ge75` |  | **100** |  |
| `prob_uh25_ge25` |  | **25**, **50**, **100** | 50 mi RM: **F**, LM: F L, MW: **L**; 100 mi RM: L, LM: **F** L, MW: L |
| `prob_uh25_ge75` |  | **25**, **50**, **100** | 100 mi RM: L, LM: F L, MW: F L |
| `prob_uh25_ge150` |  | **100** | 100 mi RM: L |

</details>

<details>
<summary>Terrain: 59 features, 6 for CIG and PIB</summary>

| Field | Point | Averages (mi) | Gradients |
|---|---|---|---|
| `aspect_cos` |  | 50, **100** | 100 mi RM: F L S, LM: F L, MW: F L |
| `aspect_sin` |  | 100 | 100 mi MW: L |
| `elev` | yes | 25, **50**, **100** | 50 mi RM: F, LM: L, MW: F; 100 mi RM: F **L**, LM: F L S, MW: F L S |
| `elev_gradx` |  | 100 | 100 mi LM: L, MW: F L |
| `elev_grady` |  | **100** | 100 mi RM: F L, LM: F L, MW: F L |
| `elev_std` |  | 100 | 100 mi RM: L, LM: F L S, MW: F L S |
| `slope` |  | 100 | 100 mi RM: S, LM: F, MW: F L |
| `slope_std` |  | 50, **100** | 100 mi RM: L S, LM: F L, MW: F L S |

</details>

<details>
<summary>Other single values: 43 features, 18 for CIG and PIB</summary>

Point values only: **`hgt_100mb`**, **`hgt_150mb`**, **`hgt_200mb`**, `hgt_250mb`, **`hgt_300mb`**, **`hgt_500mb`**, **`hgt_700mb`**, **`hgt_850mb`**, **`hgt_925mb`**, **`motion_bunkers_lm_spd`**, `motion_bunkers_lm_u`, `motion_bunkers_lm_v`, **`motion_bunkers_rm_v`**, **`motion_mean_0_6km_spd`**, `motion_mean_0_6km_u`, **`motion_mean_0_6km_v`**, `sfc_t2m`, `sfc_u_bunkers_lm_rot`, `sfc_u_bunkers_rm_rot`, **`sfc_u_mean_0_6km_rot`**, `sfc_wspd10`, **`solar_alt`**, **`solar_cos_zen`**, `solar_ghi`, **`solar_toa`**, `tdspread_d200`, **`tdspread_d250`**, `tdspread_d300`, `tdspread_d400`, `tmp_d25`, `tmp_d50`, `tmp_d75`, **`tmp_d100`**, `tmp_d125`, `tmp_d200`, `tmp_d250`, `tmp_d300`, `tmp_d350`, `tmp_d400`, `tmp_d450`, `tmp_d500`, `tmp_d600`, `tmp_d700`.

</details>

<!-- v4.1 features: end -->

## Data and training

v4.1's dataset has 4,271 valid hours from December 2020 to December 2026, each at leads 6, 12
and 18: 26.3 million rows. It holds hours picked for having 20 or more reports, 423 more hours with
EF2+ tornadoes, 370 with weak tornadoes, 488 with no tornadoes and 100 with no reports at all. The
added hours get extra weight where they stand in for many similar ones. Training and calibration
use US grid cells only.

| UTC weekday | Use |
|---|---|
| Monday to Friday | training |
| Saturday | calibration and model choices |
| Sunday | held out for scoring |

**Exact periods**

| | v4.0 | v4.1 |
|---|---|---|
| **Training** (Monday to Friday) | 2020-12-07 21Z to 2026-12-22 20Z, 2,748 hours | 2020-12-07 21Z to 2026-12-22 20Z, 3,038 hours |
| **Calibration** (Saturday) | 2020-12-19 15Z to 2026-08-29 22Z, 415 hours | same as v4.0 |
| **Scoring, busy hours** (Sunday) | 2020-12-20 11Z to 2026-09-20 00Z, 364 hours | same as v4.0 |

Times are valid hours in UTC. These are the first and last hours used; the hours in between are a
selection, not every hour. Tornado scoring stops at the end of 2025.

The data is not in git. The HRRR cache is about 1.3 TB and the current dataset about 540 GB. The code, trained models and notebooks are in git.

```bash
# 1. Build a dataset from hours with enough severe reports (streams to <name>_parts/)
FIGS_MEMBER_WORKERS=6 FIGS_MAX_TASKS_PER_CHILD=16 \
python -m figs.cli build-data --start 2020-12-02 --end 2026-12-22 \
  --out Data/processed/figs_v4_1.parquet --bands 6,12,18 --min-reports 20 \
  --workers 8 --flush-every 10 --min-free-gb 100

# 2. Add an exact list of hours (CSV with a valid_time column)
python -m figs.cli build-data --hours-file Data/processed/figs_v4_1_extra_hours.csv \
  --out Data/processed/figs_v4_1.parquet --bands 6,12,18 --workers 8 --resume

# 3. Train with v4.1's settings (about 35 minutes on an 18-core Mac). The feature lists are
#    JSON arrays of names. Add --resume to continue an interrupted run.
python -m figs.cli train --stream --us-only --parquet Data/processed/figs_v4_1.parquet \
  --models Data/models_new --hour-weights Data/processed/figs_v4_1_extra_hours.csv \
  --calib-skip-hours Data/processed/figs_v4_1_extra_hours.csv \
  --features Data/processed/figs_v4_1_features.json --trees 600 \
  --dist-features Data/processed/figs_v4_1_dist_features.json \
  --dist-trees tor=50,wind=10,hail=50 --max-delta-step 1 \
  --backend lightgbm --calibrator logistic --bags 3 \
  --depth 6 --num-leaves 48 --min-child-samples 300 --min-child-weight 20 \
  --colsample 0.5 --reg-lambda 5 --max-bin 63 --lr 0.04

# 4. Score the compared versions on the held-out Sundays (only new scores are computed)
python -m figs.model.compare
```

**Other dataset tools**

```bash
# After changing the report rules: rewrite the labels into a new dataset (no HRRR needed)
python -m figs.cli relabel-data --parquet Data/processed/old.parquet \
  --out Data/processed/new.parquet --workers 4

# Rank features and write the top N for train --features
python -m figs.cli select-features --parquet Data/processed/figs_v4.parquet \
  --n 600 --out Data/processed/top600.json

# Add new feature columns to an existing dataset from the HRRR cache
python -m figs.cli augment-data --parquet Data/processed/figs_v4.parquet --workers 8
```

`figs/model/prune.py` holds the pruning tests used to choose v4.1's size.

**Memory:** with `--stream`, bags of 2.1 million rows fit on a 64 GB Mac. Without it, LightGBM
briefly needs about 2.5 times the feature matrix (26 KB per row at 6,560 features), so limit rows
with `--max-rows-per-band`.

## Command reference

### build-data flags & env vars

| flag / env | default | effect |
|---|---|---|
| `--start` / `--end` | — | dates to take severe-report hours from |
| `--out PATH` | — | dataset name; parts go in `<name>_parts/` |
| `--members N` | 6 | time-lagged ensemble members (probability fields) |
| `--bands h1,h2,…` | 6,12,18,24,30,36,42,48 | one sample per lead hour, per severe hour |
| `--min-reports N` | 1 | only build hours with ≥ N severe reports |
| `--hours-file CSV` | — | build exactly these valid hours instead of `--start`/`--end` |
| `--resume` | off | keep existing part files and build only the missing samples |
| `--workers N` | 1 | samples built concurrently (separate processes) |
| `--flush-every N` | 25 | write a parquet part-file every N samples |
| `--neg-keep F` | 0.025 | share of ordinary "no event" cells kept |
| `--min-free-gb N` | 50 | hard-stop (+checkpoint) when free disk drops below |
| `--temporal` | off | add previous/following-hour fields (~3× size) |
| `FIGS_MEMBER_WORKERS` | 6 | concurrent member downloads within a sample |
| `FIGS_MAX_TASKS_PER_CHILD` | 16 | recycle a worker after N samples (caps eccodes memory) |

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

### train flags

| flag | default | effect |
|---|---|---|
| `--backend` | mlx | `lightgbm` or `mlx`. Every released version uses `lightgbm`; `--stream` needs it |
| `--calibrator` | logistic | probability calibrator (`logistic` robust to sparse bins; `isotonic`) |
| `--bags N` | 3 | bagging: N hazard models/band, each all-positives + a disjoint 1/N negative fold, averaged |
| `--stream` | off | LightGBM only: bin the data part by part so few bags can use every negative |
| `--hour-weights CSV` | — | with `--stream`: extra weight for hours that stand in for many similar ones (capped at 25) |
| `--calib-skip-hours CSV` | — | with `--stream`: hours (`valid_time` column) to leave out of calibration |
| `--us-only` | off | with `--stream`: train and calibrate on US cells only, where storm reports exist (for v4.1) |
| `--resume` | off | with `--stream`: keep the models already in `--models` and train the rest |
| `--features JSON` | all | train on a feature list written by `select-features` |
| `--dist-features JSON` | same as `--features` | with `--stream`: features for the conditional intensity and PIB models, from among `--features` |
| `--dist-trees` | `--trees` | with `--stream`: trees per bin for those models: one number, or one per hazard (`tor=50,wind=10,hail=50`, v4.1's setting) |
| `--max-rows-per-band N` | none | cap a band's (per-bag) TRAIN rows; with `--stream` it thins only negatives, without it whole files are skipped |
| `--val-rows N` | 1,000,000 | cap validation rows (ignored with `--stream`, which uses them all) |
| `--max-bin N` | 255 | LightGBM feature bins; lower (63/127) cuts histogram RAM at wide feature counts |
| `--num-leaves N` | 2^depth | leaves/tree; set below the ceiling to regularize |
| `--min-child-samples` / `--min-child-weight` | 20 / 1.0 | min rows / min sum-hessian per leaf (raise for rare classes) |
| `--max-delta-step` | 1 | LightGBM hazard models: caps each leaf's step so rare-event models do not overshoot (0 = no cap). Training stops with an error if a model still overshoots |
| `--colsample` / `--subsample` / `--reg-lambda` | 0.7 / 0.7 / 1.0 | per-tree feature & row fractions, L2 |
| `--trees` / `--depth` / `--lr` | 300 / 6 / 0.05 | boosting rounds, max depth, learning rate |

### predict flags

| flag | default | effect |
|---|---|---|
| `--run TIME` | — | HRRR cycle, e.g. `2024-05-21T12` (UTC) |
| `--fmax N` | 36 | forecast through hour N (the models are trained through 18) |
| `--workers N` | 4 | forecast hours run at once, each in its own process |
| `--members N` | 6 | time-lagged ensemble members |
| `--models DIR` | `Data/models` | model folder |
| `--nc PATH` | `Data/products/figs_<run>….nc` | netCDF to write; loaded instead if it already has these hours |
| `--no-cache` | off | ignore a saved netCDF and run again |
| `--out DIR` | `Data/products/<run>/` | folder for the maps |
| `--no-plots` | off | write only the netCDF |
| `--temporal` | off | include previous/following-hour fields (must match training) |

Saved forecasts do not record which model made them. Move them to a folder per version, such as
`Data/products/v3/`, before switching models.

## Notebooks

Run these with the `met` kernel.

| Notebook | What it does |
|---|---|
| `01_case_analysis` | Forecast one run and compare it with SPC outlooks and reports |
| `02_training_progress` | Training metrics, reliability and calibration |
| `03_feature_dependence` | Which features matter and how |
| `04_csi_accuracy` | Critical success index and accuracy |
| `05_report_database` | The storm reports behind the labels |
| `06_version_comparison` | v1.1, v2.1, v3 (as released and recalibrated) and later versions scored on the same held-out Sundays |
| `07_case_maps` | Forecast maps for 67 past cases against practically perfect verification, SPC and the reports. Pick cases, or set up your own run, hours and versions; finished figures are kept on disk |
| `W01`, `W02` | FIGS-W wildfire case analysis and training progress |

`notebooks/_build_notebooks.py <name>.ipynb` rebuilds one notebook from its template.
**Always give a name:** with none, it overwrites every notebook, including your edits.

## Repository layout

| Path | Contents |
|---|---|
| `figs/data` | HRRR download, grid, ensemble, storm reports, labels, dataset builder |
| `figs/features` | thermodynamics, hodographs, storm motions, spatial means and gradients |
| `figs/model` | training, calibration, prediction, fast tree evaluation, pruning tests, version scoring |
| `figs/products` | probability, CIG, PIB and categorical maps, animations, netCDF, SPC outlooks, case maps |
| `figs_w` | FIGS-W, the wildfire version |
| `notebooks` | analysis notebooks and the scripts that build them |
| `Data/models` | current models (older versions are in git history) |
| `Data/hrrr`, `Data/processed`, `Data/reports`, `Data/products` | caches, datasets and forecasts (not in git) |

## Environment

Conda env `met` (Python 3.14) on Apple Silicon. `requirements.txt` lists the packages;
`eccodes` is easiest to install with conda.

- `data/grid.py` does the Lambert Conformal transform in NumPy, because PROJ is fragile in this
  environment.
- Feature calculations were checked against MetPy on single columns: Bunkers motions and layer SRH
  (exact for the same motion), SBCAPE/MLCAPE within about 7%, and DCAPE within about 25%.
- `Reference-ReportDB` supplies the storm report database and tornado tracks. It is a separate
  local project and is not in git; training and report plots need it. HRRR comes from the
  NOAA `noaa-hrrr-bdp-pds` S3 bucket.
