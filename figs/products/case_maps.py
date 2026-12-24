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
    "2024-05-19 18Z": {"hours": (1, 12), "role": _SUNDAY},
    "2025-05-18 18Z": {"hours": (1, 12), "role": _SUNDAY},
}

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
EFU_COLOR = "#8c8c8c"
EF_LABELS = ["EF0", "EF1", "EF2", "EF3", "EF4+"]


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


def find_predictions(case: str, version: str) -> Path | None:
    """The version's saved file for this run that covers every mapped hour."""
    import xarray as xr

    first, last = CASES[case]["hours"]
    folder = PRODUCTS / PANELS[version]["folder"]
    for path in sorted(folder.glob(f"figs_{parse(case):%Y%m%d_%HZ}*.nc")):
        with xr.open_dataset(path) as ds:
            if set(range(first, last + 1)) <= {int(f) for f in ds["fxx"].values}:
                return path
    return None


def status() -> pd.DataFrame:
    """Which predictions are saved, by case and version."""
    return pd.DataFrame({v: {c: "saved" if find_predictions(c, v) else "missing" for c in CASES}
                         for v in PANELS})


def fill(versions=None, *, workers: int = 2) -> None:
    """Run and save the missing predictions (f01-12) for versions whose models exist.
    Downloads any HRRR files that are not cached."""
    from ..model import compare, predict

    with tempfile.TemporaryDirectory() as tmp:
        for v in versions or PANELS:
            spec = PANELS[v]
            missing = [c for c in CASES if find_predictions(c, v) is None]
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
                run = parse(c)
                predict.predict_or_load(run, range(1, 13), models, workers=workers, cache=False,
                                        out_path=folder / f"figs_{run:%Y%m%d_%HZ}_f01-12.nc")


def observed_between(start: datetime, end: datetime, hazard: str) -> pd.DataFrame:
    """Tornado tracks, or wind/hail reports, from ``start`` to ``end`` (UTC). Wind is
    thunderstorm gusts only. After the last tornado in the SPC track database, tornadoes
    are preliminary point reports, which are mostly unrated."""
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
        return r[reports.TRACK_COLUMNS]
    return r


@lru_cache(maxsize=1)
def _last_track_time() -> datetime:
    try:
        t = reports._svrgis_module().load_svrgis()["utc_dt"].max()
    except Exception:  # noqa: BLE001 - no track database: use point reports
        return datetime.min.replace(tzinfo=timezone.utc)
    return t.to_pydatetime().replace(tzinfo=timezone.utc)


def observed(case: str, hazard: str) -> pd.DataFrame:
    """Observed events within 30 minutes of any mapped hour (as in the training labels)."""
    first, last = CASES[case]["hours"]
    pad = timedelta(minutes=30)
    return observed_between(parse(case) + timedelta(hours=first) - pad,
                            parse(case) + timedelta(hours=last) + pad, hazard)


def period_max(case: str, version: str, hazard: str):
    """(probability, CIG) maxima over the mapped hours, or None if not saved."""
    path = find_predictions(case, version)
    if path is None:
        return None
    first, last = CASES[case]["hours"]
    p = {f: d for f, d in netcdf.read_predictions(path).items() if first <= f <= last}
    out = summary.cumulative_categorical(
        hazard, {f: d[f"p_{hazard}"] for f, d in p.items()},
        {f: np.nan_to_num(d[f"dist_{hazard}"]) for f, d in p.items()})
    return out["prob"], out["cig"]


def _obs_points(hazard, obs):
    a, b = ("slon", "slat") if hazard == "tor" else ("lon", "lat")
    return obs[a].to_numpy(float), obs[b].to_numpy(float)


def _map_box(proj, fields, hazard, obs, aspect):
    """Map box (projection meters) around the drawn probabilities and the central 90% of
    observed events, widened to ``aspect`` so panels fill their space. Also returns how
    many events fall outside it."""
    import cartopy.crs as ccrs

    lat, lon = grid.figs_latlon()
    pc = ccrs.PlateCarree()
    boxes = []
    top = np.max([f[0] for f in fields if f is not None] or [np.zeros(lat.shape)], axis=0)
    top = np.where(grid.us_mask(), top, 0)               # reports only cover the US
    area = top >= SPC_PROB_LEVELS[hazard][2]             # weak distant areas do not count,
    if not area.any():                                   # unless there is nothing stronger
        area = top >= SPC_PROB_LEVELS[hazard][1]
    if area.any():
        q = proj.transform_points(pc, lon[area], lat[area])[:, :2]
        boxes.append((*q.min(0), *q.max(0)))
    pts = proj.transform_points(pc, *_obs_points(hazard, obs))[:, :2] if len(obs) else np.empty((0, 2))
    if len(pts):
        boxes.append((*np.quantile(pts, .05, axis=0), *np.quantile(pts, .95, axis=0)))
    if not boxes:                                        # nothing to show: the whole grid
        q = proj.transform_points(pc, lon.ravel(), lat.ravel())[:, :2]
        boxes.append((*q.min(0), *q.max(0)))
    b = np.array(boxes)
    (x0, y0), (x1, y1) = b[:, :2].min(0) - 1e5, b[:, 2:].max(0) + 1e5
    h = max(y1 - y0, (x1 - x0) / aspect, 9e5)            # at least 900 km tall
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
            color = EFU_COLOR if t.ef < 0 else plots.EF_COLORS[min(int(t.ef), 4)]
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
        n = obs.ef.clip(upper=4).value_counts()
        items = [(e, EFU_COLOR if e < 0 else plots.EF_COLORS[e], "EFU/unrated" if e < 0 else EF_LABELS[e])
                 for e in range(-1, 5) if n.get(e, 0)]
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


def plot_case(case: str, hazard: str):
    """The four-panel figure for one hazard. Returns the matplotlib figure."""
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import matplotlib.pyplot as plt

    fields = {v: period_max(case, v, hazard) for v in PANELS}
    obs = observed(case, hazard)
    levels = SPC_PROB_LEVELS[hazard]
    proj = ccrs.LambertConformal(central_longitude=-97.5, central_latitude=38.5)
    box, outside = _map_box(proj, fields.values(), hazard, obs, aspect=1.45)
    fig, axs = plt.subplots(2, 2, figsize=(13, 10.4), dpi=200, subplot_kw={"projection": proj},
                            layout="constrained")
    cf = None
    for ax, (v, f) in zip(axs.flat, fields.items()):
        notes = [t for t in (feature_count(v), current_period(v)) if t]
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
        cf = draw_forecast(ax, hazard, prob, cig)
        draw_observed(ax, hazard, obs)
        ax.set_title(head, loc="left", weight="bold")
        ax.set_title(f"max {100 * np.nanmax(prob):.0f}%", loc="right", color="0.35", fontsize=10)
    if cf is not None:
        cb = fig.colorbar(cf, ax=axs, orientation="horizontal", shrink=.6, aspect=45, pad=.02, ticks=levels)
        cb.ax.set_xticklabels([f"{100 * p:g}%" for p in levels])
        cb.set_label("Highest hourly probability in the period")
    fig.legend(handles=legend_items(hazard, obs), loc="outside lower center", ncols=9, frameon=False,
               handlelength=2.2)
    first, last = CASES[case]["hours"]
    t0, t1 = (parse(case) + timedelta(hours=h) for h in (first, last))
    fig.suptitle(f"{NAMES[hazard]}, {case} run, valid {t0:%b %-d %HZ} to {t1:%b %-d %HZ}\n"
                 f"{CASES[case]['role']}" + (f"; {outside} observed outside the map" if outside else ""),
                 fontsize=13)
    return fig
