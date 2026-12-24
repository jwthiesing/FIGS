"""Training orchestration with lead-time banding and calibration.

Trains, per lead-time band (``config.LEAD_BANDS``) when an ``fxx`` column is
present (else one pooled model):
  * three binary hazard models — p(tor), p(wind), p(hail);
  * three multiclass conditional-intensity models (positive cells, known bin);
  * a probability calibrator per hazard, fit on the validation split.

Models are saved as ``{group}_{band}.pkl`` (band = band name or 'pooled') plus
``calib_{hazard}_{band}.pkl`` and ``feature_cols.json``. The nadocast weekly
split (``split`` column) selects train vs validation rows; sample weights flow
through ``GBDTModel`` (subsample-with-reweighting).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import HAZARDS, LEAD_BANDS, MODELS
from ..data.dataset import dataset_feature_columns, iter_features, read_split, scan_rows
from .calibrate import Calibrator
from .wrapper import GBDTModel




def _fmt(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m{s:02d}s"


def _clear_mlx_cache():
    """Return MLX's cached unified-memory buffers to the OS (MLX pools freed
    arrays, so without this RSS climbs across successive fits)."""
    try:
        import mlx.core as mx

        for fn in ("clear_cache", "reset_peak_memory"):
            f = getattr(mx, fn, None) or getattr(getattr(mx, "metal", None), fn, None)
            if callable(f):
                f()
    except Exception:  # noqa: BLE001
        pass


def select_features(parquet_path: str, n_features: int, *, max_rows_per_band: int = 400_000,
                    n_trees: int = 200, seed: int = 0, out_csv=None) -> list[str]:
    """Rank all dataset features and return the top ``n_features`` (sorted).

    Fits a lighter pilot LightGBM model for every hazard, conditional-intensity and
    PIB target in every lead band (TRAIN split only, so validation/test stay clean),
    normalizes each model's gain to sum to 1, and averages: hazards get half of the
    total weight, intensity and PIB a quarter each."""
    import lightgbm as lgb

    feats = dataset_feature_columns(parquet_path)
    score = {k: np.zeros(len(feats)) for k in ("hazard", "intensity", "pib")}
    count = dict.fromkeys(score, 0)
    aux = [c for h in HAZARDS for c in (h, f"{h}_bin", f"{h}_pib")] + ["weight"]
    from ..data.dataset import read_dataset

    present = set(read_dataset(parquet_path, columns=["fxx"])["fxx"].unique())
    for bi, b in enumerate(LEAD_BANDS):
        if not any(b.fmin <= f <= b.fmax for f in present):
            continue
        X, a = read_split(parquet_path, feature_cols=feats, aux_cols=aux, split="train",
                          filters=[("fxx", ">=", b.fmin), ("fxx", "<=", b.fmax)],
                          cap=max_rows_per_band, bag=bi % 3, n_bags=3,
                          positive_cols=list(HAZARDS), seed=seed + bi)
        w = a["weight"].to_numpy(np.float32).copy()
        w[~(a[list(HAZARDS)].to_numpy() > 0).any(axis=1)] *= 3   # one of 3 negative folds
        for h in HAZARDS:
            pos = a[h].to_numpy() == 1
            for kind, y, rows in (("hazard", a[h].to_numpy(), slice(None)),
                                  ("intensity", a[f"{h}_bin"].to_numpy(), None),
                                  ("pib", a[f"{h}_pib"].to_numpy(), None)):
                if rows is None:
                    rows = np.where(pos & (y >= 0))[0]
                    if len(rows) < 50:
                        continue
                yy = y[rows]
                if len(np.unique(yy)) < 2:
                    continue
                m = lgb.LGBMClassifier(
                    n_estimators=n_trees if kind == "hazard" else n_trees // 2,
                    learning_rate=0.08, num_leaves=48, max_depth=6, colsample_bytree=0.3,
                    subsample=0.7, subsample_freq=1, reg_lambda=5.0, min_child_samples=100,
                    min_child_weight=5.0 if kind == "hazard" else 1e-3, max_bin=63,
                    max_delta_step=1.0 if kind == "hazard" else 0.0,
                    force_col_wise=True, verbose=-1, random_state=seed)
                m.fit(X[rows], yy, sample_weight=w[rows])
                g = m.booster_.feature_importance("gain").astype(float)
                if g.sum() > 0:
                    score[kind] += g / g.sum()
                    count[kind] += 1
                print(f"  [select] {b.name} {h} {kind}: {len(yy):,} rows", flush=True)
        del X, a
    parts = {k: score[k] / max(count[k], 1) for k in score}
    total = 0.5 * parts["hazard"] + 0.25 * parts["intensity"] + 0.25 * parts["pib"]
    rank = pd.DataFrame({"feature": feats, "score": total, **parts}).sort_values(
        "score", ascending=False)
    if out_csv:
        rank.to_csv(out_csv, index=False)
    return sorted(rank["feature"].head(n_features))


def bag_rows(rows: pd.DataFrame, n_bags: int, *, cap=None, seed: int = 0) -> list[pd.DataFrame]:
    """Split a band's TRAIN rows (from ``scan_rows``) into bags: every bag has all
    positive rows and its own 1/n_bags of the negatives, drawn from every hour.
    ``cap`` (rows per bag) thins only negatives, at random. Negative weights are
    raised by the inverse of the kept share, so each bag stays unbiased."""
    pos = (rows[list(HAZARDS)].to_numpy() > 0).any(axis=1)
    n_neg = int((~pos).sum())
    share = 1.0 / n_bags
    if cap is not None:
        if cap <= pos.sum():
            raise ValueError(f"cap {cap:,} is below the {pos.sum():,} positive rows")
        share = min(share, (cap - pos.sum()) / max(n_neg, 1))
    u = np.random.default_rng(seed).random(len(rows))
    out = []
    for k in range(n_bags):
        neg = ~pos & (u >= k * share) & (u < (k + 1) * share)
        b = rows[pos | neg].copy()
        w = b["weight"].to_numpy(np.float32, copy=True)
        w[neg[pos | neg]] /= share
        b["weight"] = w
        out.append(b)
    return out


def _binned(parquet_path, rows, feats, params, reference, threads):
    """LightGBM Dataset of ``rows`` binned part by part (1 byte per value, against 4
    for the raw matrix plus LightGBM's own copies)."""
    import lightgbm as lgb

    blocks = iter_features(parquet_path, rows, feats, threads=threads)

    class Part(lgb.Sequence):
        batch_size = 1 << 30                       # one slice = the whole part

        def __init__(self, n):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, idx):                # LightGBM reads the parts in order
            X = next(blocks)
            if not (isinstance(idx, slice) and idx.start == 0 and idx.stop == self.n == len(X)):
                raise RuntimeError("LightGBM read the parts out of order")
            return X

    sizes = rows.groupby("part", sort=True).size()
    return lgb.Dataset([Part(int(n)) for n in sizes], reference=reference, params=params,
                       weight=rows["weight"].to_numpy(np.float32)).construct()


def train_streamed(parquet_path: str, out_dir: str | None = None, *,
                   max_rows_per_band: int | None = None, calibrator: str = "logistic",
                   n_bags: int = 3, features: list[str] | None = None, hour_weights=None,
                   calib_skip_hours=None, us_only: bool = False, resume: bool = False,
                   dist_features: list[str] | None = None, dist_trees: dict | None = None,
                   threads: int = 8, bin_sample: int = 200_000,
                   seed: int = 0, **hp) -> dict:
    """Train every lead band with LightGBM without holding a raw feature matrix, so
    a few bags can cover ALL negatives. Same model files as ``train_all``.

    Per band: (1) read the positives plus a sample of rows; the sample sets the bin
    edges, the positives train the intensity and PIB models; (2) per bag, stream its
    rows into a binned Dataset shared by the three hazard fits; (3) stream every
    validation row through all bags, then score and calibrate the bag mean.
    ``calib_skip_hours`` (CSV with valid_time) leaves those hours out of validation
    and calibration. ``us_only`` trains and calibrates on US cells only: storm reports
    cover nothing else, so other cells are not real non-events.
    ``dist_features`` and ``dist_trees`` ({hazard: trees per bin}) give the intensity and
    PIB models their own settings; the features must be among ``features``. ``resume``
    keeps model files that already exist in ``out_dir`` (calibrators are always refit)."""
    import time

    import lightgbm as lgb
    from sklearn.metrics import average_precision_score, roc_auc_score

    all_feats = dataset_feature_columns(parquet_path)
    feats = list(features) if features is not None else all_feats
    missing = sorted(set(feats) - set(all_feats))
    if missing:
        raise ValueError(f"{len(missing)} requested features not in dataset: {missing[:5]}")
    dist_cols = None
    if dist_features is not None:
        at = {f: j for j, f in enumerate(feats)}
        missing = sorted(set(dist_features) - set(at))
        if missing:
            raise ValueError(f"{len(missing)} intensity/PIB features are not among the "
                             f"probability models' features: {missing[:5]}")
        dist_cols = np.sort([at[f] for f in dist_features])
    out_dir = Path(out_dir) if out_dir else MODELS
    out_dir.mkdir(parents=True, exist_ok=True)
    cols_file = out_dir / "feature_cols.json"
    if resume and cols_file.exists() and json.loads(cols_file.read_text()) != feats:
        raise ValueError(f"cannot resume: {cols_file} has a different feature list")
    if not resume and any(out_dir.glob("*.pkl")):
        raise ValueError(f"{out_dir} already holds models; use resume or an empty folder")
    cols_file.write_text(json.dumps(feats))

    t0 = time.time()

    def log(msg):
        print(f"[{_fmt(time.time() - t0)}] {msg}", flush=True)

    def new_model(task, **own):
        return GBDTModel(task=task, backend="lightgbm", **{**hp, **own})

    def save(model, path):                         # never leave a half-written model
        tmp = path.with_suffix(".tmp")
        model.save(tmp)
        tmp.replace(path)

    params = new_model("binary").lgb_train_params()
    aux = [f"{h}{s}" for h in HAZARDS for s in ("", "_bin", "_pib")]
    if us_only:
        from ..data import grid

        us = grid.us_mask()
        aux += ["iy", "ix"]
    metrics: dict = {}
    for b in LEAD_BANDS:
        rows = scan_rows(parquet_path, aux_cols=aux, fmin=b.fmin, fmax=b.fmax,
                         hour_weights=hour_weights, threads=threads)
        if us_only:
            rows = rows[us[rows["iy"].to_numpy(), rows["ix"].to_numpy()]].reset_index(drop=True)
        train = rows[rows["split"] == "train"]
        val = rows[rows["split"] == "validation"]
        if not len(train):
            continue
        if calib_skip_hours is not None:
            skip = pd.to_datetime(pd.read_csv(calib_skip_hours)["valid_time"], utc=True)
            val = val[~pd.to_datetime(val["valid_time"], utc=True).isin(skip)]
        bags = bag_rows(train, n_bags, cap=max_rows_per_band, seed=seed)
        log(f"{b.name}: {len(train):,} train rows, {[len(x) for x in bags]} per bag; "
            f"{len(val):,} validation rows; {len(feats)} features")

        path = {(h, k): out_dir / f"hazard_{h}_{b.name}{f'_bag{k}' if n_bags > 1 else ''}.pkl"
                for h in HAZARDS for k in range(n_bags)}
        dist = {(kind, h): out_dir / f"{kind}_{h}_{b.name}.pkl"
                for kind in ("intensity", "pib") for h in HAZARDS}
        todo_dist = {key: p for key, p in dist.items() if not (resume and p.exists())}
        todo_bags = [k for k in range(n_bags)
                     if not (resume and all(path[h, k].exists() for h in HAZARDS))]

        # --- (1) bin edges + intensity / PIB models ---
        ref = None
        if todo_dist or todo_bags:
            pos = (train[list(HAZARDS)].to_numpy() > 0).any(axis=1)
            pick = np.random.default_rng(seed + 1).choice(
                bags[0].index, min(bin_sample, len(bags[0])), replace=False)
            in_sample = train.index.isin(pick)
            sub = train[pos | in_sample] if todo_dist else train[in_sample]
            X = np.empty((len(sub), len(feats)), np.float32)
            off = 0
            for block in iter_features(parquet_path, sub, feats, threads=threads):
                X[off:off + len(block)] = block
                off += len(block)
            ref = lgb.Dataset(X[sub.index.isin(pick)], params=params).construct()
            log(f"{b.name}: bin edges from {len(pick):,} rows")
            for (kind, h), p in todo_dist.items():
                y = sub[f"{h}_{'bin' if kind == 'intensity' else 'pib'}"].to_numpy()
                idx = np.where((sub[h].to_numpy() == 1) & (y >= 0))[0]
                if idx.size >= 50 and np.unique(y[idx]).size >= 2:
                    own = {"n_estimators": dist_trees[h]} if dist_trees else {}
                    m = new_model("multiclass", **own)
                    m.columns = dist_cols
                    m.fit(X[idx], y[idx], sample_weight=sub["weight"].to_numpy()[idx])
                    save(m, p)
                    log(f"{b.name}: {kind} {h} ({idx.size:,} rows)")
            del X, sub

        # --- (2) hazard bags ---
        for k in todo_bags:
            dset = _binned(parquet_path, bags[k], feats, params, ref, threads)
            log(f"{b.name}: bag {k} loaded ({len(bags[k]):,} rows)")
            for h in HAZARDS:
                save(new_model("binary").fit_dataset(dset, bags[k][h].to_numpy()), path[h, k])
                log(f"{b.name}: bag {k} {h} trained")
            del dset
        del ref

        # --- (3) validation: score + calibrate the bag mean ---
        models = {key: GBDTModel.load(p) for key, p in path.items()}
        pva = {h: np.zeros(len(val)) for h in HAZARDS}
        off, buf = 0, []

        def flush():
            nonlocal off, buf
            if buf:
                X = np.concatenate(buf)
                for (h, _), m in models.items():
                    pva[h][off:off + len(X)] += m.predict_pos(X) / n_bags
                off, buf = off + len(X), []

        for block in iter_features(parquet_path, val, feats, threads=threads):
            buf.append(block)
            if sum(map(len, buf)) >= 50_000:
                flush()
        flush()
        assert off == len(val)
        w = val["weight"].to_numpy(np.float64)
        for h in HAZARDS:
            y = val[h].to_numpy()
            if len(np.unique(y)) < 2:
                continue
            save(Calibrator(method=calibrator).fit(pva[h], y, sample_weight=w),
                 out_dir / f"calib_{h}_{b.name}.pkl")
            metrics[f"p_{h}_{b.name}"] = {
                "auc": float(roc_auc_score(y, pva[h], sample_weight=w)),
                "auprc": float(average_precision_score(y, pva[h], sample_weight=w)),
                "n": len(y), "pos": int(y.sum()), "bags": n_bags}
            log(f"{b.name}: {h} calibrated, {metrics[f'p_{h}_{b.name}']}")
        (out_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def train_all(parquet_path: str, out_dir: str | None = None, *,
              band: bool = True, calibrate: bool = True, max_rows_per_band: int | None = None,
              val_rows: int | None = 1_000_000, backend: str = "mlx",
              calibrator: str = "logistic", n_bags: int = 3,
              features: list[str] | None = None, **hp) -> dict:
    """Train all model groups (per lead band when banding) + calibrators, **streaming
    one lead band at a time** from the parquet so the full dataset never has to fit
    in memory. ``max_rows_per_band`` caps a band's (per-bag) train rows.

    ``n_bags`` > 1 enables **bagging**: per band/hazard, train K hazard models, each
    on ALL positive rows plus a disjoint 1/K fold of the negatives, so the ensemble
    covers all stored negatives despite the per-model RAM ceiling (and the averaged
    prediction is smoother). The conditional-intensity model is trained once (all
    positives live in every bag); the calibrator is fit on the bag-MEAN validation
    prediction. Logs per-(band, hazard, bag) progress + ETA."""
    import time

    feats = dataset_feature_columns(parquet_path)
    if features is not None:                       # pruned set (see select_features)
        missing = sorted(set(features) - set(feats))
        if missing:
            raise ValueError(f"{len(missing)} requested features not in dataset: {missing[:5]}")
        feats = list(features)
    out_dir = Path(out_dir) if out_dir else MODELS
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "feature_cols.json").write_text(json.dumps(feats))
    print(f"{len(feats)} features; streaming per lead band", flush=True)

    # detect banding from the schema (is fxx present?)
    import pyarrow.parquet as pq
    from ..data.dataset import _dataset_target, read_dataset
    target = _dataset_target(parquet_path)
    src = sorted(Path(target).glob("*.parquet"))[0] if Path(target).is_dir() else target
    has_fxx = "fxx" in pq.read_schema(src).names
    use_bands = band and has_fxx
    if use_bands:
        # keep only bands that actually have TRAIN rows (cheap fxx/split scan), so
        # the model count + ETA reflect reality instead of all 8 nominal bands.
        meta = read_dataset(parquet_path, columns=["fxx", "split"])
        tr_mask = meta["split"] == "train"
        bands = [b for b in LEAD_BANDS
                 if (tr_mask & (meta["fxx"] >= b.fmin) & (meta["fxx"] <= b.fmax)).any()]
        del meta
        print(f"populated bands: {[b.name for b in bands]}", flush=True)
    else:
        bands = [None]
    metrics: dict = {}
    n_bags = max(1, int(n_bags))
    total = len(bands) * len(HAZARDS) * n_bags   # hazard fits (the dominant work)
    step, t0 = 0, time.time()

    from sklearn.metrics import average_precision_score, roc_auc_score

    label_cols = ([h for h in HAZARDS] + [f"{h}_bin" for h in HAZARDS]
                  + [f"{h}_pib" for h in HAZARDS])
    aux_cols = label_cols + ["weight"]
    for b in bands:
        tag = "pooled" if b is None else b.name
        filters = None if b is None else [("fxx", ">=", b.fmin), ("fxx", "<=", b.fmax)]
        tl = time.time()
        # validation matrix: read ONCE, shared across bags (calibrates the bag-mean).
        Xva, aux_va = read_split(parquet_path, feature_cols=feats, aux_cols=aux_cols,
                                 split="validation", filters=filters, cap=val_rows)
        yva = {h: aux_va[h].to_numpy(np.int8) for h in HAZARDS}
        wva = aux_va["weight"].to_numpy(np.float32)
        del aux_va
        print(f" band {tag}: {len(Xva):,} val rows; training {n_bags} bag(s) "
              f"(loaded val {_fmt(time.time()-tl)})", flush=True)

        # bag loop: each bag = all positives + a disjoint negative fold. Accumulate
        # the bag predictions on the shared val set to calibrate/score the MEAN.
        pva_sum = {h: np.zeros(len(Xva), np.float64) for h in HAZARDS}
        used_bags, rows_per_bag = 0, 0
        for k in range(n_bags):
            Xtr, aux_tr = read_split(parquet_path, feature_cols=feats, aux_cols=aux_cols,
                                     split="train", filters=filters, cap=max_rows_per_band,
                                     bag=(k if n_bags > 1 else None), n_bags=n_bags,
                                     positive_cols=list(HAZARDS))
            if len(Xtr) == 0:
                continue
            ytr = {h: aux_tr[h].to_numpy(np.int8) for h in HAZARDS}
            ybin = {h: aux_tr[f"{h}_bin"].to_numpy(np.int8) for h in HAZARDS}
            ypib = {h: aux_tr[f"{h}_pib"].to_numpy(np.int8) for h in HAZARDS}
            wtr = aux_tr["weight"].to_numpy(np.float32)
            if n_bags > 1:
                # This bag holds ALL positives but only ~1/n_bags of the negatives,
                # so scale negative weights by n_bags to keep it an UNBIASED
                # reweighted sample (else the bag over-weights positives -> biased-
                # high p, which the calibrator then over-corrects). Negatives are the
                # any-hazard-negative rows (the build's downsampled, weight>1 cells).
                is_pos = np.zeros(len(wtr), dtype=bool)
                for h in HAZARDS:
                    is_pos |= ytr[h] == 1
                wtr = wtr.copy()
                wtr[~is_pos] *= n_bags
            rows_per_bag = len(Xtr)
            del aux_tr
            _clear_mlx_cache()
            suffix = f"_bag{k}" if n_bags > 1 else ""
            for h in HAZARDS:
                ts = time.time()
                hm = GBDTModel(task="binary", backend=backend, **hp)
                hm.fit(Xtr, ytr[h], sample_weight=wtr)  # mlx unweighted; lightgbm native weights
                hm.save(out_dir / f"hazard_{h}_{tag}{suffix}.pkl")
                if len(np.unique(yva[h])) > 1:
                    pva_sum[h] += hm.predict_pos(Xva)
                del hm
                # conditional-intensity + PIB models: trained ONCE (all positives are
                # in every bag, so bag 0's positive subset is the full positive set).
                if k == 0:
                    idx = np.where((ytr[h] == 1) & (ybin[h] >= 0))[0]
                    if idx.size >= 50 and np.unique(ybin[h][idx]).size >= 2:
                        im = GBDTModel(task="multiclass", backend=backend, **hp)
                        im.fit(Xtr[idx], ybin[h][idx], sample_weight=wtr[idx])
                        im.save(out_dir / f"intensity_{h}_{tag}.pkl")
                        del im
                    # PIB (peak-intensity-bin) multiclass: positive cells with a known
                    # PIB (rated wind mph / hail size present). Separate subsystem.
                    pidx = np.where((ytr[h] == 1) & (ypib[h] >= 0))[0]
                    if pidx.size >= 50 and np.unique(ypib[h][pidx]).size >= 2:
                        pm = GBDTModel(task="multiclass", backend=backend, **hp)
                        pm.fit(Xtr[pidx], ypib[h][pidx], sample_weight=wtr[pidx])
                        pm.save(out_dir / f"pib_{h}_{tag}.pkl")
                        del pm
                _clear_mlx_cache()
                step += 1
                elapsed = time.time() - t0
                eta = elapsed / step * (total - step)
                print(f"  [{step}/{total}] {tag} {h:4s} bag {k} ({rows_per_bag:,} rows) "
                      f"in {_fmt(time.time()-ts)} | elapsed {_fmt(elapsed)}, ETA {_fmt(eta)}",
                      flush=True)
            used_bags += 1
            del Xtr, ytr, ybin, wtr
            _clear_mlx_cache()

        # score + calibrate the BAG-MEAN validation prediction
        for h in HAZARDS:
            if used_bags and len(np.unique(yva[h])) > 1:
                pva = pva_sum[h] / used_bags
                auc = float(roc_auc_score(yva[h], pva))
                metrics[f"p_{h}_{tag}"] = {"auc": auc,
                                           "auprc": float(average_precision_score(yva[h], pva)),
                                           "n": len(yva[h]), "pos": int(yva[h].sum()),
                                           "bags": used_bags}
                if calibrate:  # base-rate recovered here via validation weights
                    Calibrator(method=calibrator).fit(pva, yva[h], sample_weight=wva).save(
                        out_dir / f"calib_{h}_{tag}.pkl")
                print(f"   {tag} {h:4s}: mean-of-{used_bags} AUC={round(auc,3)}", flush=True)
        del Xva, yva, wva
        _clear_mlx_cache()
    return metrics
