"""FIGS command-line entry points.

Subcommands:
  build-data  Build a training matrix from severe-report hours over a date range,
              sampling each severe valid hour from one primary run per lead band
              (issuance-capped ensemble).
  train       Train all model groups (lead-banded) + calibrators from a parquet.
  predict     Run a HRRR cycle through the models and render SPC-style products.

Examples:
  python -m figs.cli build-data --start 2024-05-01 --end 2024-05-31 --out Data/processed/may24.parquet
  python -m figs.cli train --parquet Data/processed/may24.parquet
  python -m figs.cli predict --run 2024-05-21T12 --fmax 36
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone

# one representative lead time per lead band (so each event is seen across bands)
DEFAULT_FXX_PER_BAND = (6, 12, 18, 24, 30, 36, 42, 48)  # 6-hourly leads, one per band


def _parse_dt(s: str) -> datetime:
    s = s.replace("T", " ")
    for fmt in ("%Y-%m-%d %H", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"unrecognized datetime: {s}")


def training_pairs(start: datetime, end: datetime, fxx_per_band=DEFAULT_FXX_PER_BAND,
                   min_reports: int = 1):  # noqa: D401
    """(primary_run, fxx) samples: each severe valid hour is paired with a primary
    run at one lead per band, so events are seen across short/medium/long ranges."""
    from .data.dataset import severe_valid_hours

    valid_hours = severe_valid_hours(start, end, min_reports=min_reports)
    pairs = []
    for v in valid_hours:
        for fxx in fxx_per_band:
            pairs.append((v - timedelta(hours=int(fxx)), int(fxx)))
    return pairs, valid_hours


def cmd_build_data(args):
    from .data.dataset import build_dataset_for_runs

    fxx_bands = tuple(int(x) for x in args.bands.split(",")) if args.bands else DEFAULT_FXX_PER_BAND
    if args.hours_file:                    # explicit valid hours instead of a date range
        import pandas as pd

        vt = pd.to_datetime(pd.read_csv(args.hours_file)["valid_time"], utc=True)
        valid_hours = sorted(t.to_pydatetime() for t in vt)
        pairs = [(v - timedelta(hours=f), f) for v in valid_hours for f in fxx_bands]
    elif args.start and args.end:
        pairs, valid_hours = training_pairs(_parse_dt(args.start), _parse_dt(args.end), fxx_bands,
                                            min_reports=args.min_reports)
    else:
        raise SystemExit("build-data needs --start and --end, or --hours-file")
    print(f"{len(valid_hours)} severe valid hours -> {len(pairs)} (run,fxx) samples")
    build_dataset_for_runs(pairs, args.out, max_members=args.members,
                           temporal=args.temporal, neg_keep=args.neg_keep,
                           min_free_gb=args.min_free_gb, workers=args.workers,
                           flush_every=args.flush_every, resume=args.resume)


def cmd_augment_data(args):
    from .data.dataset import augment_features

    target = augment_features(args.parquet, max_members=args.members,
                              temporal=args.temporal, workers=args.workers)
    print(f"augmented dataset: {target}")


def cmd_relabel_data(args):
    from .data.dataset import relabel_dataset

    print("relabeled dataset:", relabel_dataset(args.parquet, args.out, workers=args.workers))


def cmd_select_features(args):
    import json
    from pathlib import Path

    from .model.train import select_features

    keep = select_features(args.parquet, args.n, max_rows_per_band=args.max_rows_per_band,
                           out_csv=str(Path(args.out).with_suffix(".csv")))
    Path(args.out).write_text(json.dumps(keep))
    print(f"kept {len(keep)} features -> {args.out}")


def _dist_trees(text: str) -> dict:
    """``50`` or ``tor=50,wind=10,hail=50`` -> trees per bin for every hazard."""
    from .config import HAZARDS

    if "=" not in text:
        return {h: int(text) for h in HAZARDS}
    trees = {k.strip(): int(v) for k, v in (part.split("=") for part in text.split(","))}
    if set(trees) != set(HAZARDS):
        raise SystemExit(f"--dist-trees needs one number, or one for each of {', '.join(HAZARDS)}")
    return trees


def cmd_train(args):
    import json
    from pathlib import Path

    from .model.train import train_all

    # only forward regularization knobs the user actually set (else wrapper defaults)
    extra = {k: v for k, v in (
        ("num_leaves", args.num_leaves),
        ("min_child_weight", args.min_child_weight),
        ("max_delta_step", args.max_delta_step),
        ("min_child_samples", args.min_child_samples),
        ("colsample_bytree", args.colsample),
        ("subsample", args.subsample),
        ("reg_lambda", args.reg_lambda),
        ("max_bin", args.max_bin),
    ) if v is not None}
    if args.features:
        extra["features"] = json.loads(Path(args.features).read_text())
    if args.stream:
        from .model.train import train_streamed

        if args.backend != "lightgbm" or args.no_band:
            raise SystemExit("--stream needs --backend lightgbm and lead bands")
        if args.dist_features:
            extra["dist_features"] = json.loads(Path(args.dist_features).read_text())
        if args.dist_trees:
            extra["dist_trees"] = _dist_trees(args.dist_trees)
        metrics = train_streamed(args.parquet, out_dir=args.models,
                                 max_rows_per_band=args.max_rows_per_band,
                                 calibrator=args.calibrator, n_bags=args.bags,
                                 hour_weights=args.hour_weights, resume=args.resume,
                                 calib_skip_hours=args.calib_skip_hours, us_only=args.us_only,
                                 n_estimators=args.trees, max_depth=args.depth,
                                 learning_rate=args.lr, **extra)
        print(json.dumps(metrics, indent=2, default=str), flush=True)
        # Everything is saved. A normal exit can hang forever in Arrow's thread pool
        # shutdown after LightGBM has run, so leave without library teardown.
        import os
        os._exit(0)
    if args.hour_weights or args.resume or args.calib_skip_hours or args.us_only \
            or args.dist_features or args.dist_trees:
        raise SystemExit("--hour-weights, --calib-skip-hours, --us-only, --resume, --dist-features "
                         "and --dist-trees need --stream")
    metrics = train_all(args.parquet, out_dir=args.models, band=not args.no_band,
                        max_rows_per_band=args.max_rows_per_band, val_rows=args.val_rows,
                        backend=args.backend, calibrator=args.calibrator, n_bags=args.bags,
                        n_estimators=args.trees, max_depth=args.depth,
                        learning_rate=args.lr, verbose=args.tree_verbose, **extra)
    print(json.dumps(metrics, indent=2, default=str))


def cmd_predict(args):
    from .model.predict import predict_or_load
    from .products.forecast import render_forecast

    run = _parse_dt(args.run)
    fxx_list = list(range(1, args.fmax + 1))
    # predict_or_load caches/writes the netCDF (same file is cache + output)
    preds = predict_or_load(run, fxx_list, models_dir=args.models,
                            max_members=args.members, temporal=args.temporal,
                            workers=args.workers, cache=not args.no_cache, out_path=args.nc)
    if not args.no_plots:
        out = render_forecast(preds, run, out_dir=args.out)   # datetime -> full valid times in titles
        print("rendered products:")
        for h, d in out.items():
            print(f"  {h}: {d}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="figs", description="FIGS severe-weather guidance")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-data", help="build training matrix from severe-report hours")
    b.add_argument("--start", default=None)
    b.add_argument("--end", default=None)
    b.add_argument("--hours-file", default=None,
                   help="CSV with a valid_time column: build exactly these valid hours "
                        "(instead of --start/--end/--min-reports)")
    b.add_argument("--out", default=None)
    b.add_argument("--members", type=int, default=6)
    b.add_argument("--bands", default=None,
                   help="comma-separated lead hours, one per band (default 6,18,30,42)")
    b.add_argument("--min-reports", type=int, default=1,
                   help="only build hours with >= this many severe reports (cuts marginal hours)")
    b.add_argument("--workers", type=int, default=1,
                   help="samples to build concurrently (separate processes); pushes more "
                        "simultaneous S3 streams when bandwidth has headroom")
    b.add_argument("--flush-every", type=int, default=25,
                   help="checkpoint the parquet every N completed samples")
    b.add_argument("--neg-keep", type=float, default=0.025)
    b.add_argument("--temporal", action="store_true",
                   help="include previous/following-hour fields (~3x storage; off by default)")
    b.add_argument("--min-free-gb", type=float, default=50.0,
                   help="stop the build if free disk drops below this (GB)")
    b.add_argument("--resume", action="store_true",
                   help="continue a crashed/partial build: keep existing part-files, skip "
                        "their (run,fxx) samples, and number new parts after them")
    b.set_defaults(func=cmd_build_data)

    a = sub.add_parser("augment-data",
                       help="add new feature columns (lapse rates + surface-boundary "
                            "gradients) to an existing parquet, reusing the GRIB cache "
                            "(no re-download, existing columns untouched)")
    a.add_argument("--parquet", required=True, help="existing dataset (parquet file or parts dir)")
    a.add_argument("--members", type=int, default=6)
    a.add_argument("--temporal", action="store_true",
                   help="also add _prev/_next variants (MUST match how the parquet was built)")
    a.add_argument("--workers", type=int, default=1,
                   help="(valid_time,fxx) samples assembled concurrently in separate processes")
    a.set_defaults(func=cmd_augment_data)

    rl = sub.add_parser("relabel-data",
                        help="copy a dataset with labels recomputed from the current report "
                             "rules (features untouched, no GRIB needed)")
    rl.add_argument("--parquet", required=True)
    rl.add_argument("--out", required=True, help="new dataset path (must differ from --parquet)")
    rl.add_argument("--workers", type=int, default=4)
    rl.set_defaults(func=cmd_relabel_data)

    sf = sub.add_parser("select-features",
                        help="rank features with pilot models (train split) and write the top N")
    sf.add_argument("--parquet", required=True)
    sf.add_argument("--n", type=int, default=1500)
    sf.add_argument("--out", required=True, help="JSON list to write (full ranking goes to .csv)")
    sf.add_argument("--max-rows-per-band", type=int, default=400_000)
    sf.set_defaults(func=cmd_select_features)

    t = sub.add_parser("train", help="train models from a parquet matrix")
    t.add_argument("--parquet", required=True)
    t.add_argument("--models", default=None)
    t.add_argument("--features", default=None,
                   help="JSON feature list from select-features (default: every dataset feature)")
    t.add_argument("--dist-features", default=None,
                   help="with --stream: JSON feature list for the intensity and PIB models, from "
                        "among --features (default: the same features)")
    t.add_argument("--dist-trees", default=None,
                   help="with --stream: trees per bin for the intensity and PIB models, e.g. 50 or "
                        "tor=50,wind=10,hail=50 (default: --trees)")
    t.add_argument("--no-band", action="store_true")
    t.add_argument("--stream", action="store_true",
                   help="lightgbm only: bin the data part by part instead of loading it raw, so "
                        "few bags can use every negative; calibrates on all validation rows")
    t.add_argument("--hour-weights", default=None,
                   help="with --stream: CSV (valid_time, hour_weight) for hours built as a sample")
    t.add_argument("--calib-skip-hours", default=None,
                   help="with --stream: CSV (valid_time) of hours to leave out of calibration")
    t.add_argument("--us-only", action="store_true",
                   help="with --stream: train and calibrate on US cells only (reports cover nothing else)")
    t.add_argument("--resume", action="store_true",
                   help="with --stream: keep models already in --models and train the rest")
    t.add_argument("--max-rows-per-band", type=int, default=None,
                   help="cap a band's TRAIN rows at read time (bounds RAM; not just a post-load subsample)")
    t.add_argument("--bags", type=int, default=3,
                   help="bagging: train N hazard models per band, each on ALL positives + a disjoint "
                        "1/N fold of negatives, averaged at predict (coverage past the RAM cap + smoothing). "
                        "1 = off. Each bag still obeys --max-rows-per-band")
    t.add_argument("--val-rows", type=int, default=1_000_000,
                   help="cap a band's validation rows read for metrics/calibration")
    t.add_argument("--trees", type=int, default=300)
    t.add_argument("--depth", type=int, default=6)
    t.add_argument("--lr", type=float, default=0.05)
    # regularization knobs (None -> wrapper default); the real overfit levers
    t.add_argument("--num-leaves", type=int, default=None,
                   help="leaves per tree (default 2**depth, the aggressive ceiling); set lower to regularize")
    t.add_argument("--max-delta-step", type=float, default=None,
                   help="LightGBM hazard models: cap on each leaf's step before the learning "
                        "rate (default 1; 0 = no cap). Stops rare-event models from overshooting")
    t.add_argument("--min-child-weight", type=float, default=None,
                   help="min sum-hessian per leaf (default 1.0 is too low for weighted rare classes; try 10-50)")
    t.add_argument("--min-child-samples", type=int, default=None,
                   help="min ROW count per leaf (weight-independent overfit guard; try 200-500)")
    t.add_argument("--colsample", type=float, default=None,
                   help="colsample_bytree (default 0.7; with ~5k features 0.4-0.5 decorrelates + speeds)")
    t.add_argument("--subsample", type=float, default=None, help="row bagging fraction (default 0.7)")
    t.add_argument("--reg-lambda", type=float, default=None, help="L2 regularization (default 1.0)")
    t.add_argument("--max-bin", type=int, default=None,
                   help="LightGBM feature bins (default 255). Lower (e.g. 63/127) cuts histogram "
                        "RAM ~linearly at wide feature counts; keep <=255. Minor accuracy cost")
    t.add_argument("--backend", default="mlx", choices=["mlx", "lightgbm"],
                   help="GBDT backend (lightgbm = fast multithreaded CPU; needs `pip install lightgbm`)")
    t.add_argument("--calibrator", default="logistic", choices=["logistic", "isotonic"],
                   help="probability calibrator (logistic=smooth/robust to sparse bins; isotonic=flexible)")
    t.add_argument("--tree-verbose", type=int, default=0,
                   help="mlx-boosting per-iteration verbosity (1 = show tree progress within each fit)")
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="forecast a HRRR cycle -> SPC-style products")
    pr.add_argument("--run", required=True)
    pr.add_argument("--fmax", type=int, default=36)
    pr.add_argument("--models", default=None)
    pr.add_argument("--out", default=None)
    pr.add_argument("--members", type=int, default=6)
    pr.add_argument("--workers", type=int, default=4,
                   help="forecast hours whose HRRR data is downloaded/assembled concurrently "
                        "(I/O-bound; ~workers feature matrices resident at once). 1 = serial")
    pr.add_argument("--temporal", action="store_true",
                   help="include previous/following-hour fields (must match training)")
    pr.add_argument("--nc", default=None,
                   help="output netCDF path (default Data/products/figs_<run>.nc); also the cache")
    pr.add_argument("--no-cache", action="store_true",
                   help="ignore any cached netCDF for this run and recompute from scratch")
    pr.add_argument("--no-plots", action="store_true", help="write only the netCDF, skip plots")
    pr.set_defaults(func=cmd_predict)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
