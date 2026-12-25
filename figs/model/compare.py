"""Score FIGS versions on the same held-out Sundays.

Each version's trained models are read from git (or from a local folder for a
version that isn't committed yet) and run on the test rows of the current dataset,
exactly as ``predict`` ensembles them: bags averaged, calibrated, then averaged over
all lead bands. The one step left out is the final spatial smoothing, which needs
whole grids and the dataset only stores a sample of cells.

Scores are cached one file per version and dataset part, so a rerun only computes
what is new (more parts, or another version)::

    python -m figs.model.compare --procs 3 --threads 3

``Accumulator`` then reduces the cached predictions to per-day histograms, so
skill scores and day-resampled confidence intervals are cheap.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_ROOT, HAZARDS, INTENSITY_BINS, PIB_LABELS, PROCESSED

ROOT = Path(__file__).resolve().parents[2]
PARTS = PROCESSED / "figs_v4_1_parts"           # the v4.0 parts plus v4.1's quiet hours
OLD_PARTS = PROCESSED / "figs_v3_labels"        # v3 dataset labels, for the pre-v4 wind labels
EXTRA_HOURS = PROCESSED / "figs_v4_1_extra_hours.csv"
CACHE = PROCESSED / "version_comparison"

# Release order. ``commit`` = the git commit holding that version's Data/models;
# ``dir`` = a local folder, used until the version is committed (skipped if absent).
# ``calib`` = a folder of calibrators that replace the ones saved with the models.
VERSIONS: dict[str, dict] = {
    "v1.0": {"commit": "55121e4", "released": "2026-06-18"},
    "v1.1": {"commit": "34545a2", "released": "2026-06-18"},
    "v2": {"commit": "99ceca6", "released": "2026-06-21"},
    "v2.1": {"commit": "d37e1db", "released": "2026-06-22"},
    "v3": {"commit": "bb3dd23", "released": "2026-06-30"},
    # v3's models with only the calibrators refit (its tornado fits had stopped early)
    "v3 recal.": {"commit": "bb3dd23", "calib": DATA_ROOT / "calib_v3_refit"},
    "v4.0": {"commit": "471d159", "released": "2026-12-24"},
    "v4.1": {"commit": "6f80558", "released": "2026-12-24"},
}


# Left out of the comparison unless named with ``--versions``.
SKIPPED = ("v1.0", "v2")


def available_versions() -> list[str]:
    """Compared versions that can be scored now: committed ones, plus local folders whose
    training has finished (the last calibrator is the last file training writes)."""
    out = []
    for v, spec in VERSIONS.items():
        if v in SKIPPED:
            continue
        need = spec.get("calib") or spec.get("dir")
        if need is None or len(list(Path(need).glob("calib_*.pkl"))) >= 9:
            out.append(v)
    return out


def _models_dir(version: str, tmp: Path) -> Path:
    spec = VERSIONS[version]
    if "commit" not in spec:
        return Path(spec["dir"])
    dest = tmp / version
    if not dest.exists():
        tar = subprocess.check_output(
            ["git", "-C", str(ROOT), "archive", spec["commit"], "Data/models"])
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(dest, filter="data")
        for f in Path(spec["calib"]).glob("calib_*.pkl") if "calib" in spec else ():
            shutil.copy(f, dest / "Data" / "models")
    return dest / "Data" / "models"


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
_W: dict = {}


def _init_worker(dirs: dict[str, str], threads: int):
    from .predict import _band_tags, _load_band_models

    os.nice(10)
    for v, d in dirs.items():
        d = Path(d)
        tags = _band_tags(d)
        models = _load_band_models(d, tags)
        for e in models.values():
            for m in [*e["hazard_bags"], e.get("intensity"), e.get("pib")]:
                if m is not None:
                    m.set_threads(threads)
        _W[v] = (json.loads((d / "feature_cols.json").read_text()), tags, models)


def _save(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)


def _dist(models, X, nbins):
    """Band-mean class distribution over ``nbins`` classes (rows x nbins)."""
    out = np.zeros((len(models), len(X), nbins), np.float32)
    for i, m in enumerate(models):
        pr = m.predict_proba(X)
        for j, c in enumerate(np.asarray(m.classes_).astype(int)):
            out[i, :, c] = pr[:, j]
    return out.mean(axis=0)


def _score_part(part: str, versions: list[str]) -> int:
    part = Path(part)
    labels = (["valid_time", "fxx", "iy", "ix", "weight"] + list(HAZARDS)
              + [f"{h}_{s}" for h in HAZARDS for s in ("sig", "bin", "pib")])
    feats = sorted(set().union(*(_W[v][0] for v in versions)))
    d = pd.read_parquet(part, columns=feats + labels + ["split"],
                        filters=[("split", "==", "test")])
    lab = d[labels].reset_index(drop=True)
    old = OLD_PARTS / part.name
    lab["wind_old"] = np.int8(-1)                # -1 = this row has no pre-v4 label
    if old.exists() and len(d):
        o = pd.read_parquet(old, columns=["valid_time", "iy", "ix", "wind", "split"],
                            filters=[("split", "==", "test")])
        if (len(o) != len(lab) or (o.iy.to_numpy() != lab.iy.to_numpy()).any()
                or (o.ix.to_numpy() != lab.ix.to_numpy()).any()):
            raise ValueError(f"{part.name}: old and new test rows do not line up")
        lab["wind_old"] = o["wind"].to_numpy(np.int8)
    for v in versions:
        cols, tags, models = _W[v]
        out = pd.DataFrame(index=range(len(d)))
        X = d[cols].to_numpy(np.float32)
        for h in HAZARDS:
            es = [models[(h, t)] for t in tags if (h, t) in models]
            if not len(X):
                out[f"p_{h}"] = np.float32([])
                continue
            ps = []
            for e in es:
                p = np.mean([m.predict_pos(X) for m in e["hazard_bags"]], axis=0)
                ps.append(e["calib"].transform(p) if "calib" in e else p)
            out[f"p_{h}"] = np.mean(ps, axis=0).astype(np.float32)
            # conditional distributions only matter where the hazard occurred
            pos = np.where(lab[h].to_numpy() > 0)[0]
            for kind, n in (("intensity", len(INTENSITY_BINS[h]["labels"])),
                            ("pib", len(PIB_LABELS))):
                ms = [e[kind] for e in es if kind in e]
                if not ms:
                    continue
                full = np.full((len(d), n), np.nan, np.float32)
                if len(pos):
                    full[pos] = _dist(ms, X[pos], n)
                for k in range(n):
                    out[f"{kind}_{h}_{k}"] = full[:, k]
        _save(out, CACHE / v / part.name)
    _save(lab, CACHE / "labels" / part.name)
    return len(d)


def _parts_with_test(parts: list[Path]) -> list[Path]:
    from concurrent.futures import ThreadPoolExecutor

    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    def has(p):
        return pc.any(pc.equal(pq.read_table(p, columns=["split"])["split"], "test")).as_py()

    with ThreadPoolExecutor(4) as ex:
        return [p for p, ok in zip(parts, ex.map(has, parts)) if ok]


def score(versions: list[str] | None = None, *, procs: int = 3, threads: int = 3,
          force: bool = False, limit: int | None = None) -> None:
    """Fill the cache for ``versions`` (default: every available one). ``force``
    rescoring is needed after retraining into the same local folder."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    versions = versions or available_versions()
    if force:
        for v in versions:
            shutil.rmtree(CACHE / v, ignore_errors=True)
    listing = CACHE / "test_parts.json"
    seen = json.loads(listing.read_text()) if listing.exists() else {}
    parts = sorted(PARTS.glob("part-*.parquet"))
    new = [p for p in parts if p.name not in seen]
    hits = {p.name for p in _parts_with_test(new)}
    seen.update({p.name: p.name in hits for p in new})
    CACHE.mkdir(parents=True, exist_ok=True)
    listing.write_text(json.dumps(seen))
    todo = []
    for p in parts:
        need = [v for v in versions if not (CACHE / v / p.name).exists()]
        if seen[p.name] and need:
            todo.append((str(p), need))
    if limit:
        todo = todo[:: max(1, len(todo) // limit)][:limit]
    print(f"versions {versions}; {len(todo)} parts to score", flush=True)
    if not todo:
        return
    with tempfile.TemporaryDirectory(prefix="figs_versions_") as td:
        used = sorted({v for _, need in todo for v in need}, key=list(VERSIONS).index)
        dirs = {v: str(_models_dir(v, Path(td))) for v in used}
        t0 = time.time()
        with ProcessPoolExecutor(procs, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(dirs, threads)) as ex:
            futs = [ex.submit(_score_part, p, need) for p, need in todo]
            for i, f in enumerate(as_completed(futs), 1):
                f.result()
                if i % 10 == 0 or i == len(futs):
                    el = time.time() - t0
                    print(f"[{i}/{len(futs)}] {el/60:.1f} min elapsed, "
                          f"~{el/i*(len(futs)-i)/60:.1f} min left", flush=True)


# --------------------------------------------------------------------------- #
# Reading the cache + skill scores
# --------------------------------------------------------------------------- #
def load(versions: list[str] | None = None, *, us_only: bool = True
         ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """(rows, {version: predictions}) for parts scored by every requested version.

    ``us_only`` keeps cells whose center is in the US. Reports cover nothing else, so
    elsewhere a storm would be counted as a non-event.

    ``rows`` adds: ``day`` (UTC date, the resampling unit), ``year``, ``group``
    (``base`` = hours with 20+ severe reports; ``ef2``/``neg`` = the hours added for
    EF2+ coverage and their no-tornado counterparts; ``weak_busy``/``weak_quiet``/
    ``none`` = v4.1's weak-tornado and no-report hours), ``w`` (the row's
    weight including the hour weight) and ``ef2_hour`` (an EF2+ tornado occurred)."""
    versions = versions or [v for v in VERSIONS if v not in SKIPPED and (CACHE / v).is_dir()]
    names = set.intersection(*({p.name for p in (CACHE / v).glob("part-*.parquet")}
                               for v in ["labels", *versions]))
    names = sorted(names)
    rd = lambda v: pd.concat([pd.read_parquet(CACHE / v / n) for n in names], ignore_index=True)
    rows = rd("labels")
    preds = {v: rd(v) for v in versions}
    if us_only:
        from ..data import grid

        keep = grid.us_mask()[rows["iy"].to_numpy(), rows["ix"].to_numpy()]
        rows = rows[keep].reset_index(drop=True)
        preds = {v: p[keep].reset_index(drop=True) for v, p in preds.items()}
    vt = pd.to_datetime(rows["valid_time"], utc=True)
    rows["valid_time"] = vt
    rows["day"] = vt.dt.strftime("%Y-%m-%d")
    rows["year"] = vt.dt.year
    ex = pd.read_csv(EXTRA_HOURS)
    ex["valid_time"] = pd.to_datetime(ex["valid_time"], utc=True)
    ex = ex.set_index("valid_time")
    rows["group"] = vt.map(ex["group"]).fillna("base")
    rows["w"] = rows["weight"] * vt.map(ex["hour_weight"]).fillna(1.0)
    hours = rows.loc[rows["tor_sig"] > 0, "valid_time"].unique()
    rows["ef2_hour"] = vt.isin(hours)
    return rows, preds


class Accumulator:
    """Per-day weighted histograms of one probability forecast.

    Every score below is a function of (positive, negative) weight per probability
    bin, summed over days, so resampling whole days is a matrix product. Days are
    the resampling unit because neighboring cells and hours are not independent."""

    # fine, roughly logarithmic bins: rare-event probabilities live near zero
    EDGES = np.unique(np.concatenate([[0.0], np.geomspace(1e-5, 0.1, 400),
                                      np.linspace(0.1, 1.0, 361)]))

    def __init__(self, p, y, w, day, days=None):
        p, w = np.asarray(p, float), np.asarray(w, float)
        y = np.asarray(y) > 0
        self.days = np.unique(day) if days is None else np.asarray(days)
        di = np.searchsorted(self.days, day)
        nb, nd = len(self.EDGES) - 1, len(self.days)
        b = np.clip(np.searchsorted(self.EDGES, p, side="right") - 1, 0, nb - 1)
        at = di * nb + b
        h = lambda m, val: np.bincount(at[m], val[m], nd * nb).reshape(nd, nb)
        self.pos, self.neg = h(y, w), h(~y, w)
        self.sum_p = h(np.ones(len(p), bool), w * p)
        self.sq = np.bincount(di, w * (p - y) ** 2, nd)

    def draws(self, n: int, seed: int = 0) -> np.ndarray:
        """Day-resampling counts (n x days); the same seed gives paired draws."""
        nd = len(self.days)
        return np.random.default_rng(seed).multinomial(nd, np.full(nd, 1 / nd), n).astype(float)

    def _totals(self, k=None):
        k = np.ones((1, len(self.days))) if k is None else k
        return k @ self.pos, k @ self.neg

    def auprc(self, k=None):
        pos, neg = self._totals(k)
        tp = np.cumsum(pos[:, ::-1], axis=1)
        fp = np.cumsum(neg[:, ::-1], axis=1)
        prec = tp / np.maximum(tp + fp, 1e-12)
        return (prec * pos[:, ::-1]).sum(axis=1) / np.maximum(tp[:, -1], 1e-12)

    def roc(self, k=None):
        """(POD, success ratio, CSI) as the probability threshold falls."""
        pos, neg = self._totals(k)
        tp = np.cumsum(pos[:, ::-1], axis=1)
        fp = np.cumsum(neg[:, ::-1], axis=1)
        tot = tp[:, -1:]
        return tp / tot, tp / np.maximum(tp + fp, 1e-12), tp / (tot + fp)

    def fpr_tpr(self, k=None):
        """ROC curve: (false alarm rate, POD), from (0, 0) to (1, 1)."""
        pos, neg = self._totals(k)
        cum = lambda a: np.pad(np.cumsum(a[:, ::-1], axis=1), ((0, 0), (1, 0)))
        tp, fp = cum(pos), cum(neg)
        return fp / np.maximum(fp[:, -1:], 1e-12), tp / np.maximum(tp[:, -1:], 1e-12)

    def auroc(self, k=None):
        fpr, tpr = self.fpr_tpr(k)
        return (np.diff(fpr, axis=1) * (tpr[:, 1:] + tpr[:, :-1]) / 2).sum(axis=1)

    def max_csi(self, k=None):
        return self.roc(k)[2].max(axis=1)

    def bss(self, k=None):
        """Brier skill score against the sample's own event frequency."""
        k = np.ones((1, len(self.days))) if k is None else k
        pos, neg = self._totals(k)
        p, n = pos.sum(axis=1), neg.sum(axis=1)
        return 1 - (k @ self.sq) / np.maximum(p * n / (p + n), 1e-12)

    def bias(self, k=None):
        """Mean forecast probability / observed frequency (1 = unbiased)."""
        k = np.ones((1, len(self.days))) if k is None else k
        return (k @ self.sum_p).sum(axis=1) / np.maximum((k @ self.pos).sum(axis=1), 1e-12)

    def reliability(self, edges, min_pos_weight: float = 0.0):
        """(mean forecast, observed frequency, positive weight) in coarse bins."""
        mid = np.searchsorted(edges, self.EDGES[:-1], side="right") - 1
        mid = np.clip(mid, 0, len(edges) - 2)
        g = lambda a: np.bincount(mid, a.sum(axis=0), len(edges) - 1)
        pos, neg, sp = g(self.pos), g(self.neg), g(self.sum_p)
        ok = pos > min_pos_weight
        return sp[ok] / (pos + neg)[ok], pos[ok] / (pos + neg)[ok], pos[ok]


def rps_by_day(dist: np.ndarray, truth: np.ndarray, day: np.ndarray, days: np.ndarray):
    """Per-day sums of the ranked probability score for a forecast distribution and
    for the climatology of the same rows: skill = 1 - forecast / climatology."""
    n = dist.shape[1]
    obs = np.arange(n)[None, :] >= truth[:, None]
    clim = np.bincount(truth, minlength=n) / len(truth)
    f = ((np.cumsum(dist, axis=1) - obs) ** 2).sum(axis=1)
    c = ((np.cumsum(clim)[None, :] - obs) ** 2).sum(axis=1)
    di = np.searchsorted(days, day)
    return np.bincount(di, f, len(days)), np.bincount(di, c, len(days))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--versions", nargs="*", choices=list(VERSIONS))
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--force", action="store_true",
                    help="rescore these versions from scratch (after a retrain)")
    ap.add_argument("--limit", type=int, help="only score this many parts (for a quick test)")
    a = ap.parse_args()
    score(a.versions, procs=a.procs, threads=a.threads, force=a.force, limit=a.limit)
