"""Verification maps comparing model versions on past cases.

One figure per hazard and case: a panel per version with the period-maximum
probability, CIG hatching, and what was observed (tornado tracks colored by EF;
nonsignificant and significant wind or hail reports). Used by
``notebooks/07_case_maps.ipynb``.

Predictions are read from ``Data/products/<folder>/``, one folder per version.
``fill`` makes the missing ones.
"""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import MODELS, PRODUCTS, SPC_PROB_LEVELS
from ..data import grid, reports
from . import netcdf, plots, summary

# v1.1 and v3 trained on none of these hours. v4 did not either, except that the two
# Sunday cases reach a Monday, which v4 trains on, at 00Z.
_SUNDAY = "held out through 23Z; v4.1 trained on hours from 00Z on, v1.1 and v3 did not"
CASES = {
    "2021-12-10 21Z": {"hours": (1, 12), "role": "calibration hours, never trained on"},
    "2024-04-27 18Z": {"hours": (1, 12), "role": "never trained on (Saturday: calibration; Sunday: test)"},
    # frame_west_of: only reports west of this longitude set that map's frame
    "2024-05-19 18Z": {"hours": (1, 12), "role": _SUNDAY, "frame_west_of": {"hail": -93.0}},
    "2025-05-18 18Z": {"hours": (1, 12), "role": _SUNDAY},
}

# More cases for the SPC / v3 / v4.1 / v4.1 light comparison: every other weekend event v3
# has forecast, with one run each: the latest synoptic one whose saved hours do not miss
# more of the start than an earlier run's. Run: (mapped hours, what happened). Every hour
# is a UTC Saturday (used only for calibration) or Sunday (held out), which no version
# trains on, and within the 18 lead hours the models train on.
_MENU = {
    "2025-03-14 18Z": ((6, 12), "Missouri and Illinois, violent tornadoes, wind and hail"),
    "2025-06-20 18Z": ((6, 12), "North Dakota, violent tornado and significant wind"),
    "2026-07-04 18Z": ((1, 12), "Central Plains and Northeast, wind and hail"),
    "2026-08-15 06Z": ((13, 18), "lower-end summer day"),
    "2026-10-09 12Z": ((12, 18), "Isaias on the Gulf Coast, no tornado or severe reports"),
    "2026-12-05 12Z": ((7, 18), "Texas to Arkansas and Louisiana, tornadoes and large hail"),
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


# The comparison covers the cases above too, with the same runs, hours and labels.
_FROM_CASES = {
    "2021-12-10 21Z": ("calibration", "Mid-South and Ohio Valley, violent long-track tornadoes"),
    "2024-04-27 18Z": ("calibration, then held out", "Oklahoma to Iowa, violent tornadoes and hail"),
    "2024-05-19 18Z": ("held out, then trained on by v4.1", "Oklahoma and Kansas, significant wind and hail"),
    "2025-05-18 18Z": ("held out, then trained on by v4.1", "Central and southern Plains, tornadoes and giant hail"),
}
COMPARISON_CASES = dict(sorted({
    **{k: {**CASES[k], "split": split, "what": what} for k, (split, what) in _FROM_CASES.items()},
    **{k: _menu_case(k, *v) for k, v in _MENU.items()}}.items()))
COMPARISON = ("v3", "v4.1", "v4.1 light")

# ``folder``: under Data/products. ``commit_of``: version whose models come from git
# (see model.compare). ``models``: a local model folder.
PANELS = {
    "v1.1": {"folder": "v1"},                 # these files were made by the v1.1 models
    "v3": {"folder": "v3", "commit_of": "v3"},
    "v4.1": {"folder": "v4.1", "models": MODELS.parent / "models_v4_1"},
    "v4.1 light": {"folder": "v4.1_light", "models": MODELS.parent / "models_v4_1_light"},
}

NAMES = {"tor": "Tornado", "wind": "Wind", "hail": "Hail"}
SIG = {"wind": (65.0, "65+ kt"), "hail": (2.0, "2+ in")}
SIG_MARKER = {"wind": ("s", 34), "hail": ("^", 48)}      # black square / triangle, size
SEVERE = {"wind": "50-64 kt", "hail": "1-1.99 in"}
# Wikipedia's rating colors (Module:Storm categories). -1: EFU/unrated.
TRACK_COLORS = {-1: "#CCCCCC", **dict(enumerate(plots.EF_COLORS)), 5: "#A188FC"}


def current_period(version: str) -> str:
    """Release date to last use, e.g. ``Jun 30 to Dec 22, 2026``. Release dates come from
    ``model.compare.VERSIONS``; last use is the newest HRRR run in the version's
    predictions folder, as a US Central date. (File dates are not used: rerunning an old
    case would change them.) Empty until the version is released."""
    from zoneinfo import ZoneInfo

    from ..model.compare import VERSIONS

    key = "v4.1" if version == "v4.1 light" else version       # released together
    if "released" not in VERSIONS.get(key, {}):
        return ""
    start = datetime.strptime(VERSIONS[key]["released"], "%Y-%m-%d").date()
    runs = [datetime.strptime("_".join(f.stem.split("_")[1:3]), "%Y%m%d_%HZ").replace(tzinfo=timezone.utc)
            for f in (PRODUCTS / PANELS[version]["folder"]).glob("figs_*.nc")]
    end = max(runs).astimezone(ZoneInfo("America/Chicago")).date() if runs else start
    if end <= start:
        return f"{start:%b %-d, %Y}"
    return f"{start:%b %-d}{'' if start.year == end.year else f', {start.year}'} to {end:%b %-d, %Y}"


@lru_cache
def feature_count(version: str) -> str:
    """E.g. ``1,200 features``, from the feature list saved with the version's models:
    a local folder, or git for versions committed there. Empty until it is trained."""
    import subprocess

    from ..model.compare import ROOT, VERSIONS

    if "commit" in VERSIONS.get(version, {}):
        text = subprocess.check_output(["git", "-C", str(ROOT), "show",
                                        f"{VERSIONS[version]['commit']}:Data/models/feature_cols.json"])
    else:
        path = PANELS[version].get("models", Path()) / "feature_cols.json"
        text = path.read_text() if path.is_file() else ""
    return f"{len(json.loads(text)):,} features" if text else ""


def parse(case: str) -> datetime:
    return datetime.strptime(case, "%Y-%m-%d %HZ").replace(tzinfo=timezone.utc)


def spec_of(case: str) -> dict:
    """Entry of a case in ``CASES`` or ``COMPARISON_CASES``."""
    spec = CASES.get(case) or COMPARISON_CASES.get(case)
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
    """The comparison cases to choose from, with what was observed and which predictions
    are saved. ``split``: only cases with ``"held out"`` or ``"calibration"`` hours."""
    if split not in (None, "held out", "calibration"):
        raise ValueError('split must be "held out", "calibration" or None')
    rows = {}
    for c, s in COMPARISON_CASES.items():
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
    """Tornado tracks, or wind/hail reports, from ``start`` to ``end`` (UTC). Wind is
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
    return r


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


def _map_box(proj, fields, hazard, obs, aspect, west_of=None):
    """Map box (projection meters): the observed events plus a margin, widened to
    ``aspect`` so panels fill their space. Stray events do not count. Forecasts do not
    either, unless nothing was observed. ``west_of``: only reports west of this longitude
    set the frame. Also returns how many events fall outside."""
    import cartopy.crs as ccrs

    pc = ccrs.PlateCarree()
    pts = proj.transform_points(pc, *_obs_points(hazard, obs))[:, :2] if len(obs) else np.empty((0, 2))
    show = pts if west_of is None else pts[_obs_points(hazard, obs)[0] < west_of]
    show = show[_not_isolated(show)]
    if not len(show):
        lat, lon = grid.figs_latlon()
        area = _risk_area(fields, hazard)
        show = proj.transform_points(pc, lon[area], lat[area])[:, :2]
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


def plot_comparison(case: str, hazard: str):
    """Two by two: the SPC outlook and v3 above v4.1 and v4.1 light. ``case``: see ``menu``."""
    return plot_case(case, hazard, ("SPC", *COMPARISON))


def plot_case(case: str, hazard: str, versions=None):
    """One hazard, a panel per version, two per row (default: all four). ``"SPC"`` is the
    SPC outlook. Returns the matplotlib figure, or None (with a note) if there were no
    reports and no forecast has a risk area."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt
    from . import spc

    versions = list(versions or PANELS)
    fields = {v: period_max(case, v, hazard) for v in versions if v != "SPC"}
    outlook = spc_outlook(case) if "SPC" in versions else None
    if outlook is not None:
        fields = {"SPC": (_spc_grid(outlook, hazard), None), **fields}
    obs = observed(case, hazard)
    if obs.empty and not _risk_area(fields.values(), hazard).any():
        print(f"{NAMES[hazard]}, {case} run: no reports and no risk areas, so no map")
        return None
    levels = SPC_PROB_LEVELS[hazard]
    proj = ccrs.LambertConformal(central_longitude=-97.5, central_latitude=38.5)
    ours = [f for v, f in fields.items() if v != "SPC"]
    # with no reports, frame FIGS's risk areas, or SPC's if FIGS has none
    framed = ours if _risk_area(ours, hazard).any() else list(fields.values())
    box, outside = _map_box(proj, framed, hazard, obs, aspect=1.45,
                            west_of=spec_of(case).get("frame_west_of", {}).get(hazard))
    rows = -(-len(versions) // 2)
    fig, axs = plt.subplots(rows, 2, figsize=(13, 5.2 * rows), dpi=200,
                            subplot_kw={"projection": proj}, layout="constrained", squeeze=False)
    cf = None
    for ax, (v, f) in zip(axs.flat, fields.items()):
        notes = [] if v == "SPC" else [t for t in (feature_count(v), current_period(v)) if t]
        head = f"{v} ({'; '.join(notes)})" if notes else v
        ax.set_extent(box, crs=proj)
        ax.add_feature(cfeature.STATES, linewidth=.4, edgecolor="0.45")
        ax.add_feature(cfeature.COASTLINE, linewidth=.5)
        if f is None:
            ax.set_title(head, loc="left", weight="bold")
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
        else:
            cf = draw_forecast(ax, hazard, prob, cig)
        draw_observed(ax, hazard, obs)
        ax.set_title(head, loc="left", weight="bold")
        if v != "SPC" or prob.any():
            ax.set_title(f"max {100 * np.nanmax(prob):.0f}%", loc="right", color="0.35", fontsize=10)
    if cf is not None:
        cb = fig.colorbar(cf, ax=axs, orientation="horizontal", shrink=.6, aspect=45, pad=.02, ticks=levels)
        cb.ax.set_xticklabels([f"{100 * p:g}%" for p in levels])
        cb.set_label("Highest hourly probability in the period" if outlook is None else
                     "FIGS: highest hourly probability in the period.  SPC: probability for the whole day, to 12Z")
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
