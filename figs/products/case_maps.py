"""Verification maps comparing model versions on past cases.

One figure per hazard and case: a panel per version with the period-maximum
probability, CIG hatching, and what was observed (tornado tracks colored by EF;
nonsignificant and significant wind or hail reports). Used by
``notebooks/07_case_maps.ipynb``.

Predictions are read from ``Data/products/<folder>/``, one folder per version.
``fill`` makes the missing ones. ``show`` displays finished figures from
``Data/products/case_maps/`` and draws only those that are missing or out of date.
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import MODELS, PROCESSED, PRODUCTS, SEVERE_THRESHOLDS, SPC_PROB_LEVELS
from ..data import grid, reports
from ..data.labels import _severe_value_threshold
from . import netcdf, plots, summary

# v1.1 and v3 trained on none of these hours. v4 did not either, except that the two
# Sunday cases reach a Monday, which v4 trains on, at 00Z.
_SUNDAY = "held out through 23Z; v4.1 trained on hours from 00Z on, the other versions did not"
CASES = {
    "2021-12-10 21Z": {"hours": (1, 12), "role": "calibration hours, never trained on"},
    "2024-04-27 18Z": {"hours": (1, 12), "role": "never trained on (Saturday: calibration; Sunday: test)"},
    # frame_west_of: only reports west of this longitude set that map's frame
    "2024-05-19 18Z": {"hours": (1, 12), "role": _SUNDAY, "frame_west_of": {"hail": -93.0}},
    "2025-05-18 18Z": {"hours": (1, 12), "role": _SUNDAY},
}

# The practically perfect / SPC / v3 / v4.1 comparison shows the cases above and these: every
# other weekend event v3 had forecast, then the other outbreaks (5 or more EF2+ tornadoes from
# 12Z to 12Z) with enough weekend hours. One run each: the latest synoptic one that does not
# miss the start. Run: (mapped hours, what happened). Every hour is a UTC Saturday (used only
# for calibration) or Sunday (held out), which no version trains on, and within the 18 lead
# hours the models train on.
_MENU = {
    "2025-03-14 18Z": ((6, 12), "Missouri and Illinois, violent tornadoes, wind and hail"),
    "2025-06-20 18Z": ((6, 12), "North Dakota, violent tornado and significant wind"),
    "2026-07-04 18Z": ((1, 12), "Central Plains and Northeast, wind and hail"),
    "2026-08-15 06Z": ((13, 18), "lower-end summer day"),
    "2026-10-09 12Z": ((12, 18), "Isaias on the Gulf Coast, no tornado or severe reports"),
    "2026-12-05 12Z": ((7, 18), "Texas to Arkansas and Louisiana, tornadoes and large hail"),
    "2021-03-27 18Z": ((1, 12), "Arkansas to Tennessee, tornadoes"),
    "2022-03-05 18Z": ((1, 12), "Iowa, violent tornado"),
    "2022-11-04 18Z": ((6, 12), "Texas, Oklahoma and Arkansas, strong tornadoes"),
    "2023-03-24 18Z": ((6, 12), "Mississippi and Alabama, violent tornado"),
    "2023-03-31 18Z": ((6, 14), "Midwest to Mississippi, very large tornado outbreak"),
    "2023-12-09 12Z": ((6, 17), "Tennessee, strong tornadoes"),
    "2024-04-26 18Z": ((6, 12), "Nebraska and Iowa outbreak, evening hours"),
    "2024-05-25 18Z": ((3, 17), "Texas to Arkansas, overnight tornadoes"),
    "2024-05-26 12Z": ((1, 11), "Missouri to Kentucky, tornadoes"),
    "2024-12-28 12Z": ((6, 18), "Texas to Alabama, large tornado outbreak"),
    "2025-03-15 12Z": ((3, 17), "Mississippi and Alabama, violent tornado"),
    "2025-04-05 18Z": ((3, 17), "Mississippi and Alabama, overnight tornadoes"),
    "2025-05-16 18Z": ((6, 12), "Missouri to Kentucky, violent tornado"),
}
_ROLES = {
    "held out": "held out: never used for training or calibration",
    "calibration": "calibration hours: never trained on, but used to calibrate and to choose v4.1's size",
    "calibration, then held out": "never trained on (calibration through 23Z, held out from 00Z)",
}


def _menu_case(run: str, hours: tuple, what: str) -> dict:
    days = {(datetime.strptime(run, "%Y-%m-%d %HZ") + timedelta(hours=h)).weekday()
            for h in range(hours[0], hours[1] + 1)}
    if not days <= {5, 6}:
        raise ValueError(f"{run}: hours {hours} reach a weekday, which the models train on")
    split = {(5,): "calibration", (6,): "held out"}.get(tuple(days), "calibration, then held out")
    far = "; past the 18 hours the models train on" if hours[1] > 18 else ""
    return {"hours": hours, "split": split, "what": what, "role": _ROLES[split] + far}


# what ``menu`` says about the cases above: (group, what happened)
_CASE_NOTES = {
    "2021-12-10 21Z": ("calibration", "Arkansas to Kentucky, violent long-track tornadoes"),
    "2024-04-27 18Z": ("calibration, then held out", "Southern Plains, tornado outbreak and large hail"),
    "2024-05-19 18Z": ("held out, then v4.1 training", "Central Plains, significant wind, tornadoes and hail"),
    "2025-05-18 18Z": ("held out, then v4.1 training", "Plains, tornadoes and very large hail"),
}
COMPARISON_CASES = {k: {**s, "split": _CASE_NOTES[k][0], "what": _CASE_NOTES[k][1]} for k, s in CASES.items()}
COMPARISON_CASES |= {k: _menu_case(k, *v) for k, v in _MENU.items()}
# Smaller tornado days since v3's release. Most are weekdays, but none of the mapped hours are in
# the v4 dataset, so no version trained on them (checked 2026-12-24; check again after a retrain).
# The last field: v4.1 trained on an earlier hour of the same day.
_SMALLER = {
    "2026-09-30 18Z": ((1, 12), "Kansas, repeated tornado reports", True),
    "2026-10-21 12Z": ((1, 12), "Arizona, two morning tornadoes and hail", False),
    "2026-10-22 12Z": ((6, 12), "New Mexico, one tornado and hail", True),
    "2026-11-02 12Z": ((7, 18), "South Dakota and Oklahoma, two weak tornadoes", False),
    "2026-12-03 12Z": ((9, 18), "Louisiana, one tornado", True),
    "2026-12-22 18Z": ((3, 12), "Southeast Texas to Oklahoma and Missouri, strong tornado, wind and hail", True),
}
COMPARISON_CASES |= {
    k: {"hours": h, "split": "not in the dataset", "what": what,
        "role": "not in the dataset: never used for training, calibration or scoring"
                + ("; v4.1 trained on an earlier hour that day" if earlier else "")}
    for k, (h, what, earlier) in _SMALLER.items()}
# one of its two wind reports is a lone one in Arizona
COMPARISON_CASES["2024-04-26 18Z"]["frame_east_of"] = {"wind": -105.0}
# frame_box (south, north, west, east): only what lies inside sets the frame, for every hazard
# frame_risk: that map's frame also takes in the whole FIGS risk area, not only the reports
COMPARISON_CASES["2026-11-02 12Z"]["frame_risk"] = ("tor",)      # Oklahoma, where v3 ran too high
COMPARISON = ("v3", "v4.1")
# Shown without v3: practically perfect, SPC and v4.1 (see plot_single)
SINGLE_CASES = {
    "2021-07-19 15Z": {"hours": (1, 12), "split": "not in the dataset",
                       "what": "North Dakota and Minnesota, severe wind and large hail",
                       "role": "not in the dataset: never used for training, calibration or scoring"},
    "2024-04-25 18Z": {"hours": (1, 18), "split": "partly training",
                       "what": "High Plains hail and brief tornadoes, then morning tornadoes in Oklahoma",
                       "role": "v4.1 trained on 3 of these 18 hours (22Z-00Z)", "frame_risk": ("tor",)},
    "2024-04-26 15Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Nebraska, Iowa and Texas, tornado outbreak (the whole event)",
                       "role": "v4.1 trained on 7 of these 12 hours (17Z-23Z) and was calibrated on 4 (00Z-03Z)",
                       "frame_east_of": {"wind": -105.0}},     # one gust in Arizona
    "2024-10-09 12Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Florida, tornado outbreak ahead of Hurricane Milton",
                       "role": "v4.1 trained on 6 of these 12 hours (16Z, 18Z-22Z)"},
    "2025-04-01 18Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Kansas and Oklahoma, hail, overnight wind and brief tornadoes",
                       "role": "v4.1 trained on 1 of these 12 hours (03Z Apr 2)",
                       # the Plains, not the brief tornadoes in California and Idaho
                       "frame_east_of": {"tor": -105.0}, "frame_risk": ("tor",)},
    "2025-06-08 18Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Texas and Oklahoma, very large hail, severe wind and a few tornadoes",
                       "role": "v4.1 trained on 4 of these 12 hours (00Z-03Z)",
                       "frame_west_of": {"tor": -93.0}, "frame_risk": ("tor",)},     # not the East
    "2025-10-18 18Z": {"hours": (1, 12), "split": "not in the dataset",
                       "what": "Arkansas, Louisiana and Mississippi, a few weak tornadoes",
                       "role": "not in the dataset: never used for training, calibration or scoring",
                       "frame_risk": ("tor",)},
    "2026-06-09 18Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Plains, very large severe wind outbreak",
                       "role": "v4.1 trained on 8 of these 12 hours (22Z-05Z)",
                       "frame_risk": ("tor",)},
    "2026-06-11 18Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Illinois, Indiana and Michigan, tornado outbreak",
                       "role": "v4.1 trained on 6 of these 12 hours (22Z-03Z)",
                       "frame_risk": ("tor",)},
    "2026-06-17 18Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Midwest to the Ohio Valley, long-lived tornado outbreak",
                       "role": "v4.1 trained on 11 of these 18 hours (all but 19Z, 20Z, 23Z, 03Z, 06Z, 10Z, 12Z)",
                       "frame_risk": ("tor",)},
    "2024-11-02 18Z": {"hours": (1, 18), "split": "held out",
                       "what": "Oklahoma, overnight tornadoes around Oklahoma City",
                       "role": "never used for training or calibration",
                       # not the small risk area on the Pacific Northwest coast
                       "frame_east_of": {"tor": -110.0}, "frame_risk": ("tor",)},
    "2026-03-06 18Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Michigan, then Oklahoma to Arkansas overnight, strong tornadoes",
                       "role": "v4.1 trained on 1 of these 18 hours (21Z) and was calibrated on 4 (00Z, 01Z, 09Z, 12Z)",
                       "frame_risk": ("tor",)},
    "2021-03-13 18Z": {"hours": (1, 12), "split": "calibration",
                       "what": "Texas Panhandle to Kansas, tornadoes",
                       "role": "v4.1 trained on none of these 12 hours and was calibrated on 3 (20Z, 21Z, 22Z)",
                       "frame_risk": ("tor",)},
    "2026-10-11 12Z": {"hours": (1, 12), "split": "held out",
                       "what": "North Carolina, morning and midday tornadoes",
                       "role": "never used for training or calibration",
                       "frame_east_of": {"tor": -90.0}, "frame_risk": ("tor",)},
    "2026-12-06 12Z": {"hours": (1, 18), "split": "held out",
                       "what": "Mississippi, Alabama and Georgia, daytime tornado outbreak",
                       "role": "never used for training or calibration",
                       "frame_risk": ("tor",)},
    "2022-04-29 18Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Kansas and Nebraska, Andover tornado",
                       "role": "v4.1 trained on 4 of these 12 hours (20Z-23Z) and was calibrated on 3 (00Z-02Z)",
                       "frame_risk": ("tor",)},
    "2026-04-17 18Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Midwest, very large tornado outbreak",
                       "role": "v4.1 trained on 5 of these 12 hours (19Z-23Z) and was calibrated on 3 (00Z-02Z)",
                       "frame_risk": ("tor",)},
    "2026-06-21 18Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Illinois, tornadoes from afternoon to overnight",
                       "role": "v4.1 trained on 2 of these 18 hours (00Z, 01Z)",
                       "frame_risk": ("tor",)},
    "2023-05-11 18Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Kansas and Oklahoma, weak tornadoes including Cole",
                       "role": "v4.1 trained on 2 of these 12 hours (00Z, 03Z)",
                       "frame_risk": ("tor",)},
    "2025-03-30 18Z": {"hours": (1, 12), "split": "partly training",
                       "what": "Midwest to the mid-South, many weak tornadoes",
                       "role": "v4.1 trained on 4 of these 12 hours (00Z, 01Z, 02Z, 05Z)",
                       "frame_risk": ("tor",), "frame_east_of": {"tor": -100}},
    # Tropical cyclones
    "2021-06-19 00Z": {"hours": (1, 18), "split": "partly calibration",
                       "what": "Claudette, Gulf Coast",
                       "role": "v4.1 was calibrated on 8 of these 18 hours (01Z to 13Z), trained on none",
                       "frame_risk": ("tor",), "frame_box": (28, 36, -92, -82)},
    "2021-07-08 00Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Elsa, Georgia to the Carolinas",
                       "role": "v4.1 trained on 1 of these 18 hours (07Z)",
                       "frame_risk": ("tor",), "frame_box": (28, 38, -84, -74)},
    "2021-07-08 18Z": {"hours": (1, 14), "split": "partly training",
                       "what": "Elsa, Carolinas to New Jersey",
                       "role": "v4.1 trained on 1 of these 14 hours (23Z)",
                       "frame_risk": ("tor",), "frame_box": (32, 42.5, -81, -71)},
    "2021-08-17 12Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Fred, Georgia and the Carolinas",
                       "role": "v4.1 trained on 3 of these 18 hours (14Z, 17Z, 20Z)",
                       "frame_risk": ("tor",), "frame_box": (29, 39, -88, -77)},
    "2021-08-18 18Z": {"hours": (1, 14), "split": "held out",
                       "what": "Fred, Mid-Atlantic to the Northeast",
                       "role": "never used for training or calibration",
                       "frame_risk": ("tor",), "frame_box": (36, 44, -81, -69)},
    "2021-08-29 18Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Ida, landfall and Gulf Coast",
                       "role": "v4.1 trained on 1 of these 18 hours (11Z)",
                       "frame_risk": ("tor",), "frame_box": (28, 36, -93, -83)},
    "2021-08-30 12Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Ida, Mississippi and Alabama",
                       "role": "v4.1 trained on 2 of these 18 hours (13Z, 22Z)",
                       "frame_risk": ("tor",), "frame_box": (28, 37, -92, -82)},
    "2021-09-01 12Z": {"hours": (1, 14), "split": "partly training",
                       "what": "Ida, Mid-Atlantic tornadoes",
                       "role": "v4.1 trained on 3 of these 14 hours (18Z, 20Z, 22Z)",
                       "frame_risk": ("tor",), "frame_box": (36, 43.5, -80, -69)},
    "2022-09-27 18Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Ian, Florida ahead of landfall",
                       "role": "v4.1 trained on 2 of these 18 hours (20Z, 01Z)",
                       "frame_risk": ("tor",), "frame_box": (24, 31, -84, -78)},
    "2023-08-30 06Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Idalia, Florida to the Carolinas",
                       "role": "v4.1 trained on 1 of these 18 hours (00Z)",
                       "frame_risk": ("tor",), "frame_box": (27, 37, -85, -75)},
    "2024-07-08 12Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Beryl, Texas and Louisiana outbreak",
                       "role": "v4.1 trained on 8 of these 18 hours (16Z, 18Z, 19Z, 20Z, 21Z, 23Z, 00Z, 01Z)",
                       "frame_risk": ("tor",), "frame_box": (28, 37, -98, -89)},
    "2024-07-10 12Z": {"hours": (1, 14), "split": "partly training",
                       "what": "Beryl, New York",
                       "role": "v4.1 trained on 1 of these 14 hours (17Z)",
                       "frame_risk": ("tor",), "frame_box": (39, 45, -83, -71)},
    "2024-08-05 18Z": {"hours": (1, 14), "split": "partly training",
                       "what": "Debby, Georgia and the Carolinas",
                       "role": "v4.1 trained on 3 of these 14 hours (23Z, 00Z, 01Z)",
                       "frame_risk": ("tor",), "frame_box": (28, 37, -85, -75)},
    "2024-08-08 12Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Debby, Carolinas and Virginia",
                       "role": "v4.1 trained on 2 of these 18 hours (21Z, 00Z)",
                       "frame_risk": ("tor",), "frame_box": (32, 41, -83, -73)},
    "2024-09-26 06Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Helene, Florida to the Carolinas ahead of landfall",
                       "role": "v4.1 trained on 1 of these 18 hours (12Z)",
                       "frame_risk": ("tor",), "frame_box": (24, 37, -86, -76)},
    "2024-09-27 00Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Helene, overnight and morning in the Carolinas",
                       "role": "v4.1 trained on 3 of these 18 hours (10Z, 16Z, 18Z)",
                       "frame_risk": ("tor",), "frame_box": (29, 38, -86, -76)},
    "2025-07-06 06Z": {"hours": (1, 18), "split": "partly training",
                       "what": "Chantal, North Carolina",
                       "role": "v4.1 trained on 1 of these 18 hours (00Z)",
                       "frame_risk": ("tor",), "frame_box": (32, 39, -82, -74)},
    "2026-10-10 12Z": {"hours": (1, 14), "split": "partly calibration",
                       "what": "Isaias, Georgia and South Carolina",
                       "role": "v4.1 was calibrated on 2 of these 14 hours (18Z, 21Z), trained on none",
                       "frame_risk": ("tor",), "frame_box": (30, 38, -84, -75)},
}

CUSTOM_CASES = {}                         # filled by ``custom``

# ``folder``: under Data/products. ``commit_of``: version whose models come from git
# (see model.compare). ``models``: a local model folder.
PANELS = {
    "v1.1": {"folder": "v1"},                 # these files were made by the v1.1 models
    "v3": {"folder": "v3", "commit_of": "v3"},
    "v4.1": {"folder": "v4.1", "commit_of": "v4.1"},
}

NAMES = {"tor": "Tornado", "wind": "Wind", "hail": "Hail"}
SIG = {"wind": (65.0, "65+ kt"), "hail": (2.0, "2+ in")}
SIG_MARKER = {"wind": ("s", 34), "hail": ("^", 48)}      # black square / triangle, size
SEVERE = {"wind": "50-64 kt", "hail": "1-1.99 in"}
# Wikipedia's rating colors (Module:Storm categories). -1: EFU/unrated.
TRACK_COLORS = {-1: "#CCCCCC", **dict(enumerate(plots.EF_COLORS)), 5: "#A188FC"}


def current_period(version: str) -> str:
    """Release date to last use, e.g. ``6/30-12/22/2026`` (both years if
    they differ). Release dates come from
    ``model.compare.VERSIONS``; last use is the newest HRRR run in the version's
    predictions folder, as a US Central date. (File dates are not used: rerunning an old
    case would change them.) Empty until the version is released."""
    from zoneinfo import ZoneInfo

    from ..model.compare import VERSIONS

    if "released" not in VERSIONS.get(version, {}):
        return ""
    start = datetime.strptime(VERSIONS[version]["released"], "%Y-%m-%d").date()
    runs = [datetime.strptime("_".join(f.stem.split("_")[1:3]), "%Y%m%d_%HZ").replace(tzinfo=timezone.utc)
            for f in (PRODUCTS / PANELS[version]["folder"]).glob("figs_*.nc")]
    end = max(runs).astimezone(ZoneInfo("America/Chicago")).date() if runs else start
    if end <= start:
        return f"{start:%-m/%-d/%Y}"
    first = f"{start:%-m/%-d}" if start.year == end.year else f"{start:%-m/%-d/%Y}"
    return f"{first}-{end:%-m/%-d/%Y}"


@lru_cache
def model_size(version: str) -> str:
    """E.g. ``600 features, 600 trees``: the probability models' features, and the trees
    in each of their bags, read from the version's saved models: a local folder, or git
    for versions committed there. Empty until it is trained."""
    import pickle
    import subprocess

    from ..model.compare import ROOT, VERSIONS

    names = "feature_cols.json", "hazard_tor_f1_6_bag0.pkl"
    if "commit" in VERSIONS.get(version, {}):
        cols, model = (subprocess.check_output(["git", "-C", str(ROOT), "show",
                                                f"{VERSIONS[version]['commit']}:Data/models/{n}"])
                       for n in names)
    else:
        paths = [PANELS[version].get("models", Path()) / n for n in names]
        if not all(f.is_file() for f in paths):
            return ""
        cols, model = (f.read_bytes() for f in paths)
    booster = pickle.loads(model)._model
    trees = getattr(booster, "booster_", booster).num_trees()
    return f"{len(json.loads(cols)):,} features, {trees:,} trees"


def parse(case: str) -> datetime:
    """The run of a case. Custom cases have their lead hours after it."""
    return datetime.strptime(case[:14], "%Y-%m-%d %HZ").replace(tzinfo=timezone.utc)


def spec_of(case: str) -> dict:
    """Entry of a case in ``CASES``, ``COMPARISON_CASES``, ``SINGLE_CASES`` or ``CUSTOM_CASES``."""
    spec = (CASES.get(case) or COMPARISON_CASES.get(case) or SINGLE_CASES.get(case)
            or CUSTOM_CASES.get(case))
    if spec is None:
        raise KeyError(f"unknown case {case!r}; see CASES and menu()")
    return spec


def run_of(case: str) -> datetime:
    spec_of(case)                                        # a clear error for unknown cases
    return parse(case)


def find_predictions(case: str, version: str) -> Path | None:
    """The version's saved file for this run that covers every mapped hour."""
    import xarray as xr

    first, last = spec_of(case)["hours"]
    folder = PRODUCTS / PANELS[version]["folder"]
    for path in sorted(folder.glob(f"figs_{run_of(case):%Y%m%d_%HZ}*.nc")):
        with xr.open_dataset(path) as ds:
            if set(range(first, last + 1)) <= {int(f) for f in ds["fxx"].values}:
                return path
    return None


def status(cases=None, versions=None) -> pd.DataFrame:
    """Which predictions are saved, by case and version."""
    return pd.DataFrame({v: {c: "saved" if find_predictions(c, v) else "missing"
                             for c in cases or CASES} for v in versions or PANELS})


def menu(split: str | None = None) -> pd.DataFrame:
    """The cases to choose from, with what was observed and which predictions are saved.
    ``split``: only cases whose group contains this, e.g. ``"held out"``, ``"calibration"`` or
    ``"training"``."""
    cases = {**COMPARISON_CASES, **SINGLE_CASES}
    if split and not any(split in s["split"] for s in cases.values()):
        raise ValueError(f"no group contains {split!r}: {sorted({s['split'] for s in cases.values()})}")
    rows = {}
    for c, s in sorted(cases.items()):
        if split and split not in s["split"]:
            continue
        tor, wind, hail = (observed(c, h) for h in ("tor", "wind", "hail"))
        unrated = len(tor) and (tor.ef < 0).all()
        a, b = s["hours"]
        rows[c] = {"lead hours": f"{a}-{b}", "group": s["split"], "what happened": s["what"], "tornadoes": len(tor),
                   "EF2+": "not rated yet" if unrated else int((tor.ef >= 2).sum()),
                   "wind": len(wind), "65+ kt": int((wind.magnitude >= SIG["wind"][0]).sum()),
                   "hail": len(hail), "2+ in": int((hail.magnitude >= SIG["hail"][0]).sum()),
                   **{v: "saved" if find_predictions(c, v) else "missing" for v in COMPARISON}}
    return pd.DataFrame(rows).T


def fill(versions=None, cases=None, *, workers: int = 2) -> None:
    """Run and save the missing predictions of ``cases`` (default: ``CASES``) for versions
    whose models exist. Downloads any HRRR files that are not cached."""
    from ..model import compare, predict

    with tempfile.TemporaryDirectory() as tmp:
        for v in versions or PANELS:
            spec = PANELS[v]
            missing = [c for c in cases or CASES if find_predictions(c, v) is None]
            if not missing:
                continue
            if "commit_of" in spec:
                models = compare._models_dir(spec["commit_of"], Path(tmp))
            elif "models" in spec and len(list(spec["models"].glob("calib_*.pkl"))) >= 9:
                models = spec["models"]
            else:
                print(f"{v}: no finished models yet, skipped")
                continue
            folder = PRODUCTS / spec["folder"]
            folder.mkdir(parents=True, exist_ok=True)
            for c in missing:
                run = run_of(c)
                a, b = (1, 12) if c in CASES else spec_of(c)["hours"]     # menu: only what is mapped
                predict.predict_or_load(run, range(a, b + 1), models, workers=workers, cache=False,
                                        out_path=folder / f"figs_{run:%Y%m%d_%HZ}_f{a:02d}-{b:02d}.nc")


def observed_between(start: datetime, end: datetime, hazard: str) -> pd.DataFrame:
    """Tornado tracks, or severe wind/hail reports, from ``start`` to ``end`` (UTC). Wind is
    thunderstorm gusts only. Tornadoes after the SPC track database ends are storm
    reports, with the track and rating of the NWS damage survey (DAT) where there is one."""
    center, half = start + (end - start) / 2, (end - start).total_seconds() / 120
    if hazard == "tor":
        tracks = reports.svrgis_tracks_in_window(center, half)
        if len(tracks) or start <= _last_track_time():
            return tracks
    days = pd.date_range(start.date(), end.date(), freq="D", tz="UTC")
    r = pd.concat([reports.reports_for_day(d.to_pydatetime()) for d in days], ignore_index=True)
    r = r[(r.hazard == hazard) & (r.time >= start) & (r.time <= end)].reset_index(drop=True)
    if hazard == "tor":
        r = r.assign(slat=r.lat, slon=r.lon, elat=r.lat, elon=r.lon,
                     ef=pd.to_numeric(r.ef, errors="coerce").fillna(-1).astype(int))
        return _add_surveys(r[reports.TRACK_COLUMNS], start, end)
    return r[r.magnitude >= _severe_value_threshold(hazard, SEVERE_THRESHOLDS)].reset_index(drop=True)


def _miles_to_path(lat, lon, path) -> np.ndarray:
    """Distance (mi) from each point to a survey track given as [[lat, lon], ...]."""
    v = np.asarray(path, float)
    k = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(v, axis=0).T))]) if len(v) > 1 else np.zeros(1)
    t = np.linspace(0, k[-1], max(2, int(k[-1] / .01) + 2))         # a vertex about every 0.7 mi
    q = np.column_stack([np.interp(t, k, v[:, 0]), np.interp(t, k, v[:, 1])]) if len(v) > 1 else v
    la, lo = np.radians(np.asarray(lat, float))[:, None], np.radians(np.asarray(lon, float))[:, None]
    qa, qo = np.radians(q[:, 0])[None], np.radians(q[:, 1])[None]
    a = np.sin((qa - la) / 2) ** 2 + np.cos(la) * np.cos(qa) * np.sin((qo - lo) / 2) ** 2
    return 2 * 3958.8 * np.arcsin(np.sqrt(a)).min(axis=1)


def _add_surveys(obs: pd.DataFrame, start: datetime, end: datetime, near: float = 5.0) -> pd.DataFrame:
    """Replace tornado reports by the surveyed track they lie on (nearest within ``near``
    miles). Survey times are unreliable, so a track is shown only if a report in the
    period belongs to it: every report of those days competes for the match. Reports with
    no track take the highest rating among survey points within 2 miles, if any."""
    from ..data import dat

    if obs.empty:
        return obs
    days = [d.to_pydatetime() for d in pd.date_range(start.date(), end.date(), freq="D", tz="UTC")]
    found = [dat.fetch_dat_day(d) for d in days]
    tracks = [t for f in found for t in f["tracks"]]
    points = [p for f in found for p in f["points"] if p["hazard"] == "tor"]
    obs = obs.reset_index(drop=True)
    out, used = [], set()
    if tracks:
        dist = np.stack([_miles_to_path(obs.slat, obs.slon, t["path"]) for t in tracks])
        for i, j in enumerate(dist.argmin(axis=0)):
            if dist[j, i] > near:
                continue
            used.add(i)
            t = tracks[j]
            (a, b), (c, d) = t["path"][0], t["path"][-1]
            out.append({"time": obs.time[i], "slat": a, "slon": b, "elat": c, "elon": d,
                        "ef": int(t["ef"]), "track": j})
    rest = obs.drop(index=list(used)).copy()
    for i in rest.index:
        ef = [p["ef"] for p in points
              if _miles_to_path([rest.slat[i]], [rest.slon[i]], [[p["lat"], p["lon"]]])[0] <= 2]
        rest.loc[i, "ef"] = max([rest.ef[i], *ef])
    both = [pd.DataFrame(out).drop_duplicates("track").drop(columns="track")] if out else []
    return (pd.concat([*both, rest[obs.columns]], ignore_index=True)
            .sort_values("time", ignore_index=True)[list(obs.columns)])


@lru_cache(maxsize=1)
def _last_track_time() -> datetime:
    try:
        t = reports._svrgis_module().load_svrgis()["utc_dt"].max()
    except Exception:  # noqa: BLE001 - no track database: use point reports
        return datetime.min.replace(tzinfo=timezone.utc)
    return t.to_pydatetime().replace(tzinfo=timezone.utc)


def observed(case: str, hazard: str) -> pd.DataFrame:
    """Observed events within 30 minutes of any mapped hour (as in the training labels)."""
    first, last = spec_of(case)["hours"]
    pad = timedelta(minutes=30)
    return observed_between(run_of(case) + timedelta(hours=first) - pad,
                            run_of(case) + timedelta(hours=last) + pad, hazard)


def period_max(case: str, version: str, hazard: str):
    """(probability, CIG) maxima over the mapped hours, or None if not saved."""
    path = find_predictions(case, version)
    if path is None:
        return None
    first, last = spec_of(case)["hours"]
    p = {f: d for f, d in netcdf.read_predictions(path).items() if first <= f <= last}
    out = summary.cumulative_categorical(
        hazard, {f: d[f"p_{hazard}"] for f, d in p.items()},
        {f: np.nan_to_num(d[f"dist_{hazard}"]) for f, d in p.items()})
    return out["prob"], out["cig"]


def _obs_points(hazard, obs):
    a, b = ("slon", "slat") if hazard == "tor" else ("lon", "lat")
    return obs[a].to_numpy(float), obs[b].to_numpy(float)


def _not_isolated(xy, near=4e5) -> np.ndarray:
    """False for stray events: fewer than 3% of the others (at least one) within 400 km."""
    if len(xy) < 10:
        return np.ones(len(xy), bool)
    dist = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
    return (dist < near).sum(axis=1) - 1 >= max(1, .03 * len(xy))


def _risk_area(fields, hazard) -> np.ndarray:
    """Where any of the forecasts draws a risk area in the US (reports only cover the US)."""
    area = np.zeros(grid.us_mask().shape, bool)
    for f in fields:
        if f is not None:
            area |= f[0] >= SPC_PROB_LEVELS[hazard][0]
    return area & grid.us_mask()


def _map_box(proj, fields, hazard, obs, aspect, west_of=None, east_of=None,
             with_risk=False, within=None):
    """Map box (projection meters): the observed events plus a margin, widened to
    ``aspect`` so panels fill their space. Stray events do not count. Forecasts do not
    either, unless nothing was observed. ``west_of`` / ``east_of``: only reports
    west / east of this longitude set the frame. ``with_risk``: the forecast risk area counts too.
    ``within`` (south, north, west, east): only what lies inside sets the frame, if anything does.
    Also returns how many events fall outside."""
    import cartopy.crs as ccrs

    pc = ccrs.PlateCarree()
    pts = proj.transform_points(pc, *_obs_points(hazard, obs))[:, :2] if len(obs) else np.empty((0, 2))
    s, n, w, e = within or (-90, 90, -180, 180)
    counts = lambda x, y: ((x < (180 if west_of is None else west_of)) & (x > (-180 if east_of is None else east_of))
                           & (x >= w) & (x <= e) & (y >= s) & (y <= n))
    show = pts
    if len(pts):
        x, y = (np.asarray(v, float) for v in _obs_points(hazard, obs))
        show = pts[counts(x, y)] if within is None or counts(x, y).any() else pts
    show = show[_not_isolated(show)]
    lat, lon = grid.figs_latlon()
    area = _risk_area(fields, hazard)
    if within is not None and (area & counts(lon, lat)).any():
        area &= counts(lon, lat)
    risk = proj.transform_points(pc, lon[area], lat[area])[:, :2]
    if not len(show):
        show = risk
    elif len(risk):                             # nor do lone events far from every risk area
        near = lambda a, b: (np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)) < 4e5).sum(axis=1)
        keep = (near(show, show) > 1) | (near(show, risk) > 0)
        show = show[keep] if keep.any() else show
        if with_risk:
            show = np.concatenate([show, risk[counts(lon[area], lat[area])]])
    (x0, y0), (x1, y1) = show.min(0), show.max(0)
    margin = max(1e5, .08 * max(y1 - y0, (x1 - x0) / aspect))
    h = max(y1 - y0 + 2 * margin, (x1 - x0 + 2 * margin) / aspect, 9e5)      # at least 900 km tall
    w = h * aspect
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = (cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2)
    inside = ((pts[:, 0] >= box[0]) & (pts[:, 0] <= box[1]) & (pts[:, 1] >= box[2]) & (pts[:, 1] <= box[3]))
    return box, int((~inside).sum())


def draw_forecast(ax, hazard, prob, cig):
    """Filled probability with CIG hatching inside the drawn area. Returns the fill."""
    import cartopy.crs as ccrs

    lat, lon = grid.figs_latlon()
    levels = SPC_PROB_LEVELS[hazard]
    cf = ax.contourf(lon, lat, prob, levels=[*levels, 1.0], colors=plots.PROB_COLORS[hazard],
                     transform=ccrs.PlateCarree())
    plots.overlay_cig(ax, lon, lat, np.where(prob >= levels[0], cig, 0))
    return cf


def draw_observed(ax, hazard, obs):
    """Tornado tracks by EF, or severe (circles) and significant (squares/triangles) reports."""
    import cartopy.crs as ccrs

    pc = ccrs.PlateCarree()
    if hazard == "tor":
        for t in obs.sort_values("ef").itertuples():          # strongest on top
            color = TRACK_COLORS[max(int(t.ef), -1)]
            xs, ys = [t.slon, t.elon], [t.slat, t.elat]
            z = 6 + 0.1 * t.ef
            if xs[0] == xs[1] and ys[0] == ys[1]:              # cartopy drops zero-length lines;
                # this dot is as wide as a track (4.0 pt outside, 2.5 pt inside)
                ax.scatter(xs[:1], ys[:1], s=3.25 ** 2, color=color, edgecolors="black", linewidths=.75,
                           transform=pc, zorder=z)
                continue
            ax.plot(xs, ys, color="black", lw=4.0, solid_capstyle="round", transform=pc, zorder=z)
            ax.plot(xs, ys, color=color, lw=2.5, solid_capstyle="round", transform=pc, zorder=z + .05)
        return
    sig = obs.magnitude >= SIG[hazard][0]
    a, b = obs[~sig], obs[sig]
    ax.scatter(a.lon, a.lat, s=13, c="white", edgecolors="black", linewidths=.7, transform=pc, zorder=6)
    marker, size = SIG_MARKER[hazard]
    # The white outline is a larger shape behind each marker: a drawn edge this thin is
    # rounded to whole pixels unevenly and cuts into the marker.
    for k, (x, y) in enumerate(zip(b.lon, b.lat)):
        z = 7 + k * 1e-3
        ax.scatter([x], [y], s=(size ** .5 + 2) ** 2, c="white", marker=marker, linewidths=0,
                   transform=pc, zorder=z)
        ax.scatter([x], [y], s=size, c="black", marker=marker, linewidths=0, transform=pc,
                   zorder=z + 5e-4)


def legend_items(hazard, obs):
    """Legend handles for ``draw_observed`` (with counts) and the CIG hatching."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.patheffects import Normal, Stroke

    if hazard == "tor":
        n = obs.ef.clip(lower=-1).value_counts()
        items = [(e, c, "EFU/unrated" if e < 0 else f"EF{e}") for e, c in TRACK_COLORS.items() if n.get(e, 0)]
        h = [Line2D([], [], color=c, lw=3, label=f"{t} ({n[e]})",
                    path_effects=[Stroke(linewidth=5, foreground="black"), Normal()]) for e, c, t in items]
    else:
        k = int((obs.magnitude >= SIG[hazard][0]).sum())
        h = [Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec="black",
                    label=f"{SEVERE[hazard]} ({len(obs) - k})"),
             Line2D([], [], ls="", marker=SIG_MARKER[hazard][0], ms=7, mfc="black", mec="black",
                    label=f"{SIG[hazard][1]}, significant ({k})")]
    return h + [Patch(facecolor="white", edgecolor="black", hatch=plots.CIG_HATCH[i] * (2 if i > 1 else 1),
                      label=f"CIG{i}") for i in (1, 2, 3)]


SPC_SIG_HATCH = "\\\\"                                  # before 2026; leans the other way from CIG2


def spc_outlook(case: str):
    """The SPC Day 1 outlook out when the case's run started (nearest issuance, as in the
    case analysis notebook), valid until 12Z."""
    from . import spc

    run, (first, last) = run_of(case), spec_of(case)["hours"]
    mid = run + timedelta(hours=(first + last) / 2)
    return spc.select_issuance(spc.fetch_spc_outlooks(mid), run, valid_time=mid)


def _spc_grid(outlook, hazard) -> np.ndarray:
    """SPC probabilities on the FIGS grid (0 outside every contour)."""
    from shapely import contains_xy
    from . import spc

    lat, lon = grid.figs_latlon()
    prob = np.zeros(lat.shape)
    for r in outlook[outlook.CATEGORY == spc.HAZARD_CATEGORY[hazard]].itertuples():
        if str(r.THRESHOLD).startswith("0."):
            prob = np.maximum(prob, float(r.THRESHOLD) * contains_xy(r.geometry, lon, lat))
    return prob


# Smoothing for the practically perfect maps. A smaller radius gives taller, narrower peaks.
# Probability uses 120 km, the usual value in SPC-style verification: one report peaks at
# about 6% (12% at 80 km, 20% at 60 km). Smaller radii match the reports better overall but
# run high for small events. CIG uses 80 km, at or near the best fit for wind and hail.
PP_SIGMA_KM = 120.0
PP_CIG_SIGMA_KM = 80.0


# Pseudo-reports of the ordinary (<CIG1) mix. Chosen by drawing the hatching from alternate
# hours of reports and checking it against the other hours (2021-2025); see CHANGELOG.
PP_CIG_PRIOR = {"tor": 2.0, "wind": 3.0, "hail": 3.0}


def practically_perfect_cig(hazard: str, obs: pd.DataFrame) -> np.ndarray:
    """CIG level (0-3) a forecaster who knew the reports could have drawn. Not a standard
    product. At each cell the reports' intensities are averaged with a
    Gaussian (a report at the cell counts 1, one ``PP_CIG_SIGMA_KM`` away 0.61), together with
    ``PP_CIG_PRIOR`` reports of the ordinary mix so that a single strong report does not
    set the level, and the resulting mix goes through the CIG rule the forecasts use.
    A tornado counts by the area within 25 miles of its track, so a long track outweighs
    a brief one; one with no length counts as one report."""
    from scipy.ndimage import gaussian_filter
    from ..config import CIG_REFERENCE, NEIGHBORHOOD_RADIUS_MI
    from ..data.labels import intensity_bin
    from . import cig

    ordinary = np.array(CIG_REFERENCE[hazard]["<CIG1"], float)
    mix = PP_CIG_PRIOR[hazard] * (ordinary / ordinary.sum())[:, None, None] * np.ones((1, *grid.us_mask().shape))
    gx, gy = _grid_xy()
    sigma = PP_CIG_SIGMA_KM * 1000
    if hazard == "tor":
        near = NEIGHBORHOOD_RADIUS_MI * 1609.344
        cell = abs(gx[0, 1] - gx[0, 0])
        cells = np.zeros_like(mix)                       # how many tornadoes of each rating reach a cell
        for o in obs.itertuples():
            k = intensity_bin(hazard, o.ef)
            if k >= 0:                                   # not EFU or unrated
                cells[k] += _track_distance(o, gx, gy) <= near
        for k, n in enumerate(cells):                    # scaled so one with no length counts 1
            mix[k] += gaussian_filter(n, sigma / cell, mode="constant") * 2 * sigma ** 2 / near ** 2
    else:
        x, y = grid.lcc_forward(*_obs_points(hazard, obs))
        for a, b, v in zip(x, y, obs.magnitude):
            k = intensity_bin(hazard, v)
            if k >= 0:
                mix[k] += np.exp(-((gx - a) ** 2 + (gy - b) ** 2) / (2 * sigma ** 2))
    return cig.derive_cig_category(hazard, mix / mix.sum(axis=0))


def _track_distance(tornado, gx, gy) -> np.ndarray:
    """Distance (m) from each grid cell to the nearest point of a tornado's track."""
    lon, lat = np.array([tornado.slon, tornado.elon], float), np.array([tornado.slat, tornado.elat], float)
    (a, c), (b, d) = grid.lcc_forward(lon, lat)
    length2 = (c - a) ** 2 + (d - b) ** 2
    t = np.clip(((gx - a) * (c - a) + (gy - b) * (d - b)) / length2, 0, 1) if length2 else 0.0
    return np.hypot(gx - a - t * (c - a), gy - b - t * (d - b))


def _grid_xy():
    gx, gy = grid.figs_xy()
    return (gx, gy) if gx.ndim == 2 else np.meshgrid(gx, gy)


def practically_perfect(hazard: str, obs: pd.DataFrame) -> np.ndarray:
    """Practically perfect forecast on the FIGS grid: the probabilities a forecaster who
    knew the reports could have drawn (Hitchens et al. 2013). Cells within 25 miles of an
    event in the period are 1, then a Gaussian smooth."""
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree
    from ..config import NEIGHBORHOOD_RADIUS_MI

    hit = np.zeros(grid.us_mask().shape)
    if obs.empty:
        return hit
    if hazard == "tor":                                  # points along each track, not only its ends
        t = np.linspace(0, 1, 101)[:, None]
        lon = (obs.slon.to_numpy(float) * (1 - t) + obs.elon.to_numpy(float) * t).ravel()
        lat = (obs.slat.to_numpy(float) * (1 - t) + obs.elat.to_numpy(float) * t).ravel()
    else:
        lon, lat = _obs_points(hazard, obs)
    gx, gy = _grid_xy()
    x, y = grid.lcc_forward(lon, lat)
    dist, _ = cKDTree(np.column_stack([x, y])).query(np.column_stack([gx.ravel(), gy.ravel()]))
    hit[dist.reshape(hit.shape) <= NEIGHBORHOOD_RADIUS_MI * 1609.344] = 1
    cell_km = abs(gx[0, 1] - gx[0, 0]) / 1000
    return gaussian_filter(hit, PP_SIGMA_KM / cell_km, mode="constant")


def plot_comparison(case: str, hazard: str):
    """Practically perfect and the SPC outlook on top, v3 and v4.1 below. ``case``: see ``menu``."""
    return plot_case(case, hazard, ("PP", "SPC", *COMPARISON))


def plot_single(case: str, hazard: str, version: str = "v4.1"):
    """Practically perfect, the SPC outlook and one version, side by side."""
    return plot_case(case, hazard, ("PP", "SPC", version))


def plot_case(case: str, hazard: str, versions=None):
    """One hazard, a panel per version (default: the SPC outlook and every version). ``"SPC"`` is the
    SPC outlook and ``"PP"`` the practically perfect forecast. Returns the matplotlib figure, or None (with a note) if there were no
    reports and no forecast has a risk area."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt
    from . import spc

    versions = list(versions or ("SPC", *PANELS))
    fields = {v: period_max(case, v, hazard) for v in versions if v in PANELS}
    outlook = spc_outlook(case) if "SPC" in versions else None
    if outlook is not None:
        fields["SPC"] = (_spc_grid(outlook, hazard), None)
    obs = observed(case, hazard)
    if "PP" in versions:
        fields["PP"] = (practically_perfect(hazard, obs), practically_perfect_cig(hazard, obs))
    fields = {v: fields[v] for v in versions}
    if obs.empty and not _risk_area(fields.values(), hazard).any():
        print(f"{NAMES[hazard]}, {case} run: no reports and no risk areas, so no map")
        return None
    levels = SPC_PROB_LEVELS[hazard]
    proj = ccrs.LambertConformal(central_longitude=-97.5, central_latitude=38.5)
    ours = [f for v, f in fields.items() if v in PANELS]
    # with no reports, frame FIGS's risk areas, or SPC's if FIGS has none
    framed = ours if _risk_area(ours, hazard).any() else list(fields.values())
    box, outside = _map_box(proj, framed, hazard, obs, aspect=1.45,
                            west_of=spec_of(case).get("frame_west_of", {}).get(hazard),
                            east_of=spec_of(case).get("frame_east_of", {}).get(hazard),
                            with_risk=hazard in spec_of(case).get("frame_risk", ()),
                            within=spec_of(case).get("frame_box"))
    cols = 2 if len(versions) in (2, 4) else min(3, len(versions))
    rows = -(-len(versions) // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(6.5 * cols, 5.2 * rows + (.8 if rows == 1 else 0)), dpi=200,
                            subplot_kw={"projection": proj}, layout="constrained", squeeze=False)
    cf = None
    for ax, (v, f) in zip(axs.flat, fields.items()):
        notes = [] if v not in PANELS else [t for t in (model_size(v), current_period(v)) if t]
        head = f"{v} ({'; '.join(notes)})" if notes else v
        ax.set_extent(box, crs=proj)
        ax.add_feature(cfeature.STATES, linewidth=.4, edgecolor="0.45")
        ax.add_feature(cfeature.COASTLINE, linewidth=.5)
        if f is None:
            ax.set_title(head, loc="left", weight="bold", fontsize=10.5)
            ax.text(.5, .5, "No predictions yet", transform=ax.transAxes, ha="center",
                    va="center", color="0.4", fontsize=13)
            continue
        prob, cig = f
        if v == "SPC":
            if not spc.plot_spc_outlook(ax, outlook, hazard, plots.PROB_COLORS[hazard], legacy_hatch=SPC_SIG_HATCH):
                ax.text(.5, .5, f"Less than {100 * levels[1]:g}% everywhere", transform=ax.transAxes,
                        ha="center", va="center", color="0.4", fontsize=13)
            issued = datetime.strptime(str(outlook.PRODISS.iloc[0]), "%Y%m%d%H%M")
            head = f"SPC Day 1 outlook (issued {issued:%b %-d %H%MZ})"
        elif v == "PP":
            head = "Practically perfect (from the reports)"
            if obs.empty:
                ax.text(.5, .5, "No reports", transform=ax.transAxes, ha="center", va="center",
                        color="0.4", fontsize=13)
            else:
                draw_forecast(ax, hazard, prob, cig)
        else:
            cf = draw_forecast(ax, hazard, prob, cig)
        draw_observed(ax, hazard, obs)
        ax.set_title(head, loc="left", weight="bold", fontsize=10.5)
        if v in PANELS or prob.any():
            ax.set_title(f"max {100 * np.nanmax(prob):.0f}%", loc="right", color="0.35", fontsize=10)
    if cf is not None:
        cb = fig.colorbar(cf, ax=axs, orientation="horizontal", shrink=.6, aspect=45, pad=.02, ticks=levels)
        cb.ax.set_xticklabels([f"{100 * p:g}%" for p in levels])
        cb.set_label("Highest hourly probability in the period" if outlook is None else
                     "FIGS: highest hourly probability in the period.  SPC: probability for the whole day, to 12Z"
                     + ("\nPractically perfect: reports in the period, smoothed" if "PP" in versions else ""))
    handles = legend_items(hazard, obs)
    if outlook is not None and (outlook[outlook.CATEGORY == spc.HAZARD_CATEGORY[hazard]].THRESHOLD == "SIGN").any():
        from matplotlib.patches import Patch
        handles.append(Patch(facecolor="white", edgecolor="black", hatch=SPC_SIG_HATCH * 2, label="SPC significant (10%+)"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles) if len(handles) <= 9 else -(-len(handles) // 2), frameon=False,
               handlelength=2.2)
    spec = spec_of(case)
    t0, t1 = (run_of(case) + timedelta(hours=h) for h in spec["hours"])
    fig.suptitle(f"{NAMES[hazard]}, {run_of(case):%Y-%m-%d %HZ} run, valid {t0:%b %-d %HZ} to {t1:%b %-d %HZ}\n"
                 f"{spec['role']}" + (f"; {outside} observed outside the map" if outside else ""),
                 fontsize=13)
    return fig


# --------------------------------------------------------------------------- #
# Your own comparison, and finished figures kept on disk
# --------------------------------------------------------------------------- #
FIGURES = PRODUCTS / "case_maps"
HOURS_USED = PROCESSED / "figs_hours_used.csv"      # hour: how v3 and v4.1 used it (remake after a retrain)
# not part of how a map is drawn: a change here does not make saved figures out of date
_NOT_DRAWING = {
    "CASES", "COMPARISON_CASES", "SINGLE_CASES", "CUSTOM_CASES", "_MENU", "_SMALLER", "_CASE_NOTES",
    "_ROLES", "_SUNDAY", "FIGURES", "HOURS_USED", "_NOT_DRAWING", "_menu_case", "menu", "status", "fill",
    "hours_used", "custom", "panels_for", "_drawing_code", "figure_path", "_draw", "figures", "show"}


def hours_used(run: datetime, hours: tuple, versions=COMPARISON) -> str:
    """How many of the mapped hours each version trained on or was calibrated on, in words."""
    if not HOURS_USED.exists():
        return "not checked which versions trained on these hours"
    used = pd.read_csv(HOURS_USED, index_col=0)
    used.index = pd.to_datetime(used.index, utc=True)
    valid = [pd.Timestamp(run + timedelta(hours=h)) for h in range(hours[0], hours[1] + 1)]
    out = []
    for v in versions:
        if v not in used:                               # v1.1: no record
            continue
        n = used[v].reindex(valid).value_counts()
        parts = [f"{verb} {n[k]}" for k, verb in (("train", "trained on"), ("calibration", "was calibrated on"))
                 if n.get(k)]
        out.append(f"{v} {' and '.join(parts)} of these {len(valid)} hours" if parts
                   else f"{v} trained on none of these {len(valid)} hours")
    return "; ".join(out) or "not checked which versions trained on these hours"


def custom(run: str, hours: tuple, versions=("v4.1",), *, west_of: dict | None = None,
           east_of: dict | None = None, whole_risk=()) -> str:
    """Set up a comparison for any run, e.g. ``custom("2026-06-11 18Z", (1, 12))``, and return
    its case name for ``show`` and ``fill``. ``hours``: first and last lead hour. ``west_of`` /
    ``east_of``: e.g. ``{"tor": -93}``, only reports on that side set the map's frame.
    ``whole_risk``: hazards whose frame also takes in the whole FIGS risk area."""
    start = parse(run)
    if start.strftime("%Y-%m-%d %HZ") != run:
        raise ValueError(f"write the run like '2026-06-11 18Z', not {run!r}")
    a, b = (int(h) for h in hours)
    longest = 48 if start.hour % 6 == 0 else 18
    if not 1 <= a <= b <= longest:
        raise ValueError(f"hours must be (first, last) between 1 and {longest} for a {start:%HZ} run, not {hours}")
    ours = [v for v in versions if v in PANELS]
    name = f"{run} f{a:02d}-{b:02d}"
    CUSTOM_CASES[name] = {
        "hours": (a, b), "split": "custom", "what": "custom",
        "role": hours_used(start, (a, b), ours) + ("; past the 18 hours the models train on" if b > 18 else ""),
        "frame_west_of": dict(west_of or {}), "frame_east_of": dict(east_of or {}),
        "frame_risk": tuple(whole_risk)}
    return name


def panels_for(case: str) -> tuple:
    """A case's usual panels: without v3 where it has no saved forecast."""
    return ("PP", "SPC", "v4.1") if case in SINGLE_CASES else ("PP", "SPC", *COMPARISON)


@lru_cache
def _drawing_code() -> str:
    """The code and settings that decide how a map looks, without the lists of cases, so
    adding a case leaves the other figures valid."""
    import ast

    from .. import config
    from . import cig, spc

    out = []
    for m in (Path(__file__), *(Path(x.__file__) for x in (plots, summary, netcdf, cig, spc, grid))):
        for node in ast.parse(m.read_text()).body:
            names = {getattr(node, "name", None)}
            for t in getattr(node, "targets", [getattr(node, "target", None)]):
                names |= {x.id for x in ast.walk(t) if isinstance(x, ast.Name)} if t is not None else set()
            if m != Path(__file__) or not names & _NOT_DRAWING:
                out.append(ast.dump(node))
    keep = ("SPC_PROB_LEVELS", "SEVERE_THRESHOLDS", "INTENSITY_BINS", "NEIGHBORHOOD_RADIUS_MI")
    return "\n".join([*out, *(f"{k}={getattr(config, k)!r}" for k in keep)])


def figure_path(case: str, hazard: str, versions=None) -> Path:
    """Where this figure is kept. The name changes with anything that changes the map: the
    case's settings, the reports, a version's predictions or label, or the drawing code."""
    import hashlib

    versions = tuple(versions or panels_for(case))
    spec = spec_of(case)
    parts = [case, hazard, versions, spec["hours"], spec["role"], hazard in spec.get("frame_risk", ()),
             *(spec.get(k, {}).get(hazard) for k in ("frame_west_of", "frame_east_of")), spec.get("frame_box"),
             observed(case, hazard).to_csv(), _drawing_code()]
    for v in versions:
        if v in PANELS:
            f = find_predictions(case, v)
            parts += [v, model_size(v), current_period(v), f and (f.name, f.stat().st_size, f.stat().st_mtime_ns)]
    key = hashlib.sha256(repr(parts).encode()).hexdigest()[:12]
    return FIGURES / f"{case.replace(' ', '_')}_{hazard}_{'-'.join(versions)}_{key}.png"


def _draw(job: tuple) -> bool:
    """Draw one figure and save it. False, with no file, if there is nothing to map."""
    import io
    import time

    import matplotlib.pyplot as plt
    from PIL import Image

    case, hazard, versions, spec, path = job
    if case not in {**CASES, **COMPARISON_CASES, **SINGLE_CASES}:
        CUSTOM_CASES[case] = spec                       # a worker process has none of its own
    for wait in (3, 6, 12, None):                       # the SPC archive often times out
        try:
            fig = plot_case(case, hazard, versions)
            break
        except Exception:  # noqa: BLE001 - raised again after the last try
            plt.close("all")
            if wait is None or "SPC" not in versions:
                raise
            time.sleep(wait)
    if fig is None:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    raw = io.BytesIO()
    fig.savefig(raw, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    # 256 colors: a third of the size, and looks the same
    Image.open(raw).convert("RGB").quantize(256, method=Image.Quantize.MEDIANCUT,
                                            dither=Image.Dither.NONE).save(tmp, "PNG", optimize=True)
    tmp.replace(path)                                   # never leaves half a file
    stem = path.stem.rsplit("_", 1)[0]
    for old in FIGURES.glob(f"{stem}_*"):               # out-of-date copies of this same figure
        if old.stem != path.stem and old.stem.rsplit("_", 1)[0] == stem:
            old.unlink(missing_ok=True)
    return True


def figures(cases, hazards=tuple(NAMES), versions=None, *, redraw: bool = False, workers: int = 6) -> list[Path]:
    """Saved figures for ``cases``, drawing those that are missing or out of date.
    ``versions``: panels, e.g. ``("SPC", "v1.1", "v3", "v4.1")`` (default: ``panels_for``).
    A hazard with no reports and no risk areas has no figure, only a printed note."""
    from concurrent.futures import ProcessPoolExecutor

    cases = [cases] if isinstance(cases, str) else list(cases)
    known = {"PP", "SPC", *PANELS}
    if versions and not set(versions) <= known:
        raise ValueError(f"panels must be among {sorted(known)}, not {sorted(set(versions) - known)}")
    if not set(hazards) <= set(NAMES):
        raise ValueError(f"hazards must be among {list(NAMES)}, not {list(hazards)}")
    jobs, paths = [], []
    for c in cases:
        panels = tuple(versions or panels_for(c))
        for h in hazards:
            path = figure_path(c, h, panels)
            paths.append(path)
            if redraw or not path.exists():
                jobs.append((c, h, panels, spec_of(c), path))
    if len(jobs) < 3:
        drawn = [_draw(j) for j in jobs]
    else:
        with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
            drawn = list(pool.map(_draw, jobs))
    empty = [j[-1] for j, done in zip(jobs, drawn) if not done]
    paths = [p for p in paths if p not in empty]
    print(f"{len(paths)} figures: {sum(drawn)} drawn, {len(paths) - sum(drawn)} already saved")
    return paths


def show(cases, hazards=tuple(NAMES), versions=None, **kwargs) -> None:
    """Display the figures of ``cases`` in a notebook (see ``figures``)."""
    from IPython.display import Image, display

    for p in figures(cases, hazards, versions, **kwargs):
        display(Image(str(p)))
