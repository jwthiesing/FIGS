"""Pruning experiments: how many (and which) features does FIGS need?

``build`` reads the dataset once and stores the US training and Saturday (validation)
rows as 1-byte bins, one file per lead band, so each experiment takes minutes. Sunday
(test) rows are never read here: depths and groups are chosen on Saturdays only.

    python -m figs.model.prune build
    python -m figs.model.prune run --name full --bags 0        # every feature
    python -m figs.model.prune rank                            # needs "full"
    python -m figs.model.prune run --name top1000 --top 1000 --bags 0

``run`` trains with the production settings and saves Saturday predictions, which
``saturday`` loads for scoring.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ..config import HAZARDS, LEAD_BANDS, PROCESSED
from ..data import grid
from ..data.dataset import dataset_feature_columns, dataset_parts, scan_rows
from .train import bag_rows

DATA = PROCESSED / "figs_v4_1.parquet"
HOURS = PROCESSED / "figs_v4_1_extra_hours.csv"
STORE = PROCESSED / "figs_v4_1_prune"
BANDS = {b.name: b for b in LEAD_BANDS if b.fmin <= 18}
AUX = [f"{h}{s}" for h in HAZARDS for s in ("", "_sig", "_bin", "_pib")] + ["iy", "ix"]
# the v4.0 training settings, plus a cap on step size (without it some models break)
HP = dict(objective="binary", num_leaves=48, max_depth=6, learning_rate=0.04, subsample=0.7,
          subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, min_child_weight=20.0,
          min_child_samples=300, max_bin=70, min_data_in_bin=1, force_col_wise=True,
          feature_pre_filter=False, verbose=-1, num_threads=18, max_delta_step=1.0)
TREES = 600


def _edges(v: np.ndarray, n: int = 61) -> np.ndarray:
    """Upper bin edges (at most 64 bins); exact zeros always get their own bin."""
    v = v[np.isfinite(v)]
    if not len(v):
        return np.zeros(1, np.float32)
    e = np.unique(np.quantile(v, np.arange(1, n + 1) / (n + 1), method="lower"))
    if (v == 0).any():
        e = np.unique(np.concatenate([e[e != 0], [-1e-35, 1e-35]]))
    return e.astype(np.float32)


def build(threads: int = 10) -> None:
    import pyarrow.parquet as pq

    STORE.mkdir(parents=True, exist_ok=True)
    feats, parts, t0 = dataset_feature_columns(DATA), dataset_parts(DATA), time.time()
    us = grid.us_mask()
    log = lambda m: print(f"[{(time.time() - t0) / 60:.1f} min] {m}", flush=True)

    def keep(d):
        return us[d["iy"].to_numpy(), d["ix"].to_numpy()]

    ef = STORE / "edges.npz"
    if not ef.exists():
        rows = scan_rows(DATA, aux_cols=["iy", "ix"])
        rows = rows[(rows["split"] == "train") & keep(rows)]
        rows = rows[rows["part"] % 8 == 0]
        rows = rows.sample(min(150_000, len(rows)), random_state=0).sort_values(["part", "row"])
        S = np.empty((len(feats), len(rows)), np.float32)
        groups = list(rows.groupby("part").indices.items())

        def sample(g):
            t = pq.read_table(parts[g[0]], columns=feats, use_threads=False)
            r = rows["row"].to_numpy()[g[1]]
            for j, c in enumerate(feats):
                S[j, g[1]] = t.column(c).to_numpy()[r]

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(sample, groups))
            es = list(ex.map(_edges, S))
        np.savez(ef, **{str(j): e for j, e in enumerate(es)})
        (STORE / "features.json").write_text(json.dumps(feats))
        log(f"bin edges from {len(rows):,} rows; NaN share {np.isnan(S).mean():.2e}; "
            f"most bins {max(map(len, es)) + 1}")
        del S
    z = np.load(ef)
    es = [z[str(j)] for j in range(len(feats))]
    for name, b in BANDS.items():
        out = STORE / f"{name}.npy"
        if out.exists():
            continue
        rows = scan_rows(DATA, aux_cols=AUX, fmin=b.fmin, fmax=b.fmax, hour_weights=HOURS)
        rows = rows[rows["split"].isin(["train", "validation"]) & keep(rows)].reset_index(drop=True)
        log(f"{name}: {rows['split'].value_counts().to_dict()}")
        X = np.empty((len(feats), len(rows)), np.uint8)
        nan = np.zeros(len(feats), np.int64)

        def load(g):
            p, idx = g
            assert idx[-1] - idx[0] + 1 == len(idx)
            t = pq.read_table(parts[p], columns=feats, use_threads=False)
            r = rows["row"].to_numpy()[idx]
            for j, c in enumerate(feats):
                v = t.column(c).to_numpy()[r]
                bad = np.isnan(v)
                x = np.searchsorted(es[j], v, side="left").astype(np.uint8)
                if bad.any():
                    x[bad] = 255
                    nan[j] += bad.sum()
                X[j, idx[0]:idx[-1] + 1] = x

        with ThreadPoolExecutor(threads) as ex:
            for i, _ in enumerate(ex.map(load, rows.groupby("part").indices.items()), 1):
                if i % 200 == 0:
                    log(f"{name}: {i} parts")
        rows.to_parquet(STORE / f"{name}_rows.parquet", index=False)
        tmp = STORE / f"{name}.tmp.npy"
        np.save(tmp, X)
        tmp.replace(out)
        log(f"{name}: saved {X.shape}, {nan.sum()} blanks")
        del X


def _matrix(band: str, cols: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """(features x rows) bins, read feature by feature."""
    mm = np.load(STORE / f"{band}.npy", mmap_mode="r")
    X = np.empty((len(cols), len(rows)), np.uint8)

    def one(j):
        X[j] = mm[cols[j]][rows]

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, range(len(cols))))
    return X


def _float(X: np.ndarray) -> np.ndarray:
    f = np.ascontiguousarray(X.T).astype(np.float32)
    f[f == 255] = np.nan
    return f


def _dataset(X, w, y=None, params=HP):
    import lightgbm as lgb

    class Rows(lgb.Sequence):
        batch_size = 50_000

        def __len__(self):
            return X.shape[1]

        def __getitem__(self, i):
            if isinstance(i, (int, np.integer)):
                return _float(X[:, i:i + 1])[0].astype(np.float64)
            return _float(X[:, i]).astype(np.float64)

    return lgb.Dataset(Rows(), weight=w, label=y, params=params).construct()


def feature_sets(top: int | None = None, drop: list[str] | None = None) -> list[str]:
    """The best ``top`` features after removing every name containing a ``drop`` text."""
    feats = json.loads((STORE / "features.json").read_text())
    if top is not None:
        feats = pd.read_csv(STORE / "ranking.csv")["feature"].tolist()
    feats = [f for f in feats if not any(d in f for d in drop or ())]
    return feats[:top] if top is not None else feats


def run(name: str, feats: list[str], bags=(0,), bands=tuple(BANDS), trees: int = TREES,
        n_bags: int = 3, hazards=HAZARDS) -> None:
    import lightgbm as lgb

    allf = {f: j for j, f in enumerate(json.loads((STORE / "features.json").read_text()))}
    cols = np.sort([allf[f] for f in feats])
    keep = set(feats)
    names = [f for f, j in sorted(allf.items(), key=lambda x: x[1]) if f in keep]
    out = STORE / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    ff = out / "features.json"
    if ff.exists() and json.loads(ff.read_text()) != sorted(feats):
        raise ValueError(f"{name} was run with a different feature list")
    ff.write_text(json.dumps(sorted(feats)))
    for band in bands:
        todo = [k for k in bags if not (out / f"{band}_bag{k}.parquet").exists()]
        if not todo:
            continue
        rows = pd.read_parquet(STORE / f"{band}_rows.parquet")
        tr = rows[rows["split"] == "train"]
        va = np.where(rows["split"] == "validation")[0]
        folds = bag_rows(tr, n_bags, seed=0)
        Xv = _matrix(band, cols, va)
        for k in todo:
            t0 = time.time()
            bag = folds[k]
            X = _matrix(band, cols, bag.index.to_numpy())
            d = _dataset(X, bag["weight"].to_numpy(np.float32))
            del X
            t1, pred, gain = time.time(), {}, {"feature": names}
            for h in hazards:
                d.set_label((bag[h].to_numpy() > 0).astype(np.float32))
                m = lgb.train({**HP, "seed": k}, d, num_boost_round=trees)
                gain[h] = m.feature_importance("gain")
                pred[f"p_{h}"] = np.concatenate([
                    m.predict(_float(Xv[:, i:i + 50_000]), num_threads=18)
                    for i in range(0, len(va), 50_000)]).astype(np.float32)
            pd.DataFrame(gain).to_parquet(out / f"{band}_bag{k}_gain.parquet")
            pd.DataFrame(pred).to_parquet(out / f"{band}_bag{k}.parquet")
            print(f"{time.strftime('%H:%M')} {name} {band} bag {k}: {len(cols)} features, {len(bag):,} rows, "
                  f"load {t1 - t0:.0f} s, train {time.time() - t1:.0f} s", flush=True)
            del d


def rank(trees: int = 100) -> pd.DataFrame:
    """Rank features by their share of gain in the "full" run's hazard models (half the
    weight) and in quick intensity and PIB models (a quarter each)."""
    import lightgbm as lgb

    feats = json.loads((STORE / "features.json").read_text())
    score = {k: np.zeros(len(feats)) for k in ("hazard", "intensity", "pib")}
    n = dict.fromkeys(score, 0)
    for f in sorted((STORE / "runs" / "full").glob("*_gain.parquet")):
        g = pd.read_parquet(f).set_index("feature").loc[feats]
        for h in HAZARDS:
            score["hazard"] += g[h].to_numpy() / g[h].sum()
            n["hazard"] += 1
    for band in BANDS:
        rows = pd.read_parquet(STORE / f"{band}_rows.parquet")
        for h in HAZARDS:
            for kind, c in (("intensity", f"{h}_bin"), ("pib", f"{h}_pib")):
                r = rows[(rows["split"] == "train") & (rows[h] > 0) & (rows[c] >= 0)]
                y = pd.factorize(r[c], sort=True)[0]
                p = {**HP, "objective": "multiclass", "num_class": int(y.max()) + 1,
                     "learning_rate": 0.08, "colsample_bytree": 0.3, "min_child_samples": 100,
                     "min_child_weight": 1e-3}
                d = _dataset(_matrix(band, np.arange(len(feats)), r.index.to_numpy()),
                             r["weight"].to_numpy(np.float32), y, p)
                g = lgb.train(p, d, num_boost_round=trees).feature_importance("gain")
                score[kind] += g / g.sum()
                n[kind] += 1
                print(f"{time.strftime('%H:%M')} rank {band} {h} {kind}: {len(r):,} rows", flush=True)
    s = {k: v / max(n[k], 1) for k, v in score.items()}
    out = pd.DataFrame({"feature": feats, **s})
    out.insert(1, "score", 0.5 * s["hazard"] + 0.25 * s["intensity"] + 0.25 * s["pib"])
    out = out.sort_values("score", ascending=False, ignore_index=True)
    out.to_csv(STORE / "ranking.csv", index=False)
    return out


def saturday(name: str, bags=(0,)) -> pd.DataFrame:
    """Saturday rows of all lead bands with the bag-mean probabilities of run ``name``."""
    out = []
    for band in BANDS:
        r = pd.read_parquet(STORE / f"{band}_rows.parquet")
        r = r[r["split"] == "validation"].reset_index(drop=True)
        p = sum(pd.read_parquet(STORE / "runs" / name / f"{band}_bag{k}.parquet") for k in bags)
        out.append(pd.concat([r, p / len(bags)], axis=1).assign(band=band))
    return pd.concat(out, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", choices=["build", "run", "rank"])
    ap.add_argument("--name")
    ap.add_argument("--top", type=int)
    ap.add_argument("--drop", nargs="*")
    ap.add_argument("--bags", nargs="*", type=int, default=[0])
    ap.add_argument("--bands", nargs="*", default=list(BANDS))
    ap.add_argument("--trees", type=int, default=TREES)
    a = ap.parse_args()
    if a.what == "build":
        build()
    elif a.what == "rank":
        rank()
    else:
        run(a.name, feature_sets(a.top, a.drop), a.bags, a.bands, a.trees)
    os._exit(0)                                    # Arrow + LightGBM can hang on exit
