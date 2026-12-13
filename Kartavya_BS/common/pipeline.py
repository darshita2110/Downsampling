"""
The one pipeline both algorithms run through (their main.py and run_all_algorithms.py call it).

    prepare_context()  : load + validate the data ONCE, draw the N_REPEATS random stratified splits
    run_algorithm()    : band selection for every K, then OA / AA / Kappa for every split and classifier
    run_baseline()     : the same evaluation with ALL bands (reference line in every graph)

Every algorithm package (algorithms/<name>/pipeline.py) provides
    NAME, DISPLAY, FAMILY, PARADIGM
    uses_labels(options) -> bool          # True = selection is repeated per split on its TRAINING pixels only
    prepare(ctx, out_dir, log, options)   # optional one-off work (e.g. the SNR pre-filter); returns a state
    select(ctx, K, state, train_idx, out_dir, log, options) -> {"bands": [...], "history": [...], "extra": {...}}
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from common import config as gcfg
from common import visualization as viz
from common.data_loader import Dataset, DatasetError
from common.evaluation import evaluate_subset
from common.sampling import describe_splits, make_splits
from common.utils import PACKAGE_ROOT, get_logger, save_json

METRICS = ["OA", "AA", "Kappa"]


# ---------------------------------------------------------------------------------------------- CLI
def build_parser(description, with_only=False):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", help="image cube: .mat/.npy/.npz/.tif/.hdr file, or a folder of single-band files")
    p.add_argument("--labels", help="ground-truth class map (2-D, 0 = unlabelled); auto-detected if omitted")
    p.add_argument("--output", help="output root folder (default: <package>/outputs)")
    p.add_argument("--ks", help="comma-separated numbers of bands, e.g. 5,10,20,30 (default: config.K_VALUES)")
    p.add_argument("--repeats", type=int, help=f"random stratified repetitions (default {gcfg.N_REPEATS})")
    p.add_argument("--train-ratio", type=float, help="training fraction per class (default 0.10; PaviaU 0.01)")
    p.add_argument("--classifiers", help="comma-separated subset of SVM,KNN,RF")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="PyTorch device")
    p.add_argument("--quick", action="store_true", help="smoke test: 3 repeats, K=10,20,30, shorter training")
    p.add_argument("--no-baseline", action="store_true", help="skip the all-bands reference evaluation")
    p.add_argument("--allow-rendered", action="store_true",
                   help="accept RGB/PNG renderings (gives CHANNEL selection, not band selection)")
    p.add_argument("--chbs-mode", choices=["unsupervised", "supervised"], help="CHBS objective (config default)")
    p.add_argument("--chbs-selector", choices=["concrete", "hard_concrete"], help="CHBS selection layer")
    p.add_argument("--drl-episodes", type=int, help="SAC training episodes per K for the DRL method")
    if with_only:
        p.add_argument("--only", help="comma-separated algorithm names (chbs, drl2s)")
    return p


def options_from_args(a):
    return {"device": a.device, "quick": a.quick, "chbs_mode": a.chbs_mode, "chbs_selector": a.chbs_selector,
            "drl_episodes": a.drl_episodes}


def ask_dataset(a):
    if a.dataset:
        return a.dataset
    try:
        s = input("Path of the dataset (cube file or folder of bands): ").strip().strip('"').strip("'")
    except EOFError:
        s = ""
    if not s:
        raise DatasetError("no dataset given (use --dataset PATH)")
    return s


# ---------------------------------------------------------------------------------------------- context
def prepare_context(a, log):
    ds = Dataset(ask_dataset(a), a.labels, allow_rendered=a.allow_rendered, logger=log)
    ratio = ds.train_ratio(a.train_ratio)
    repeats = a.repeats or (3 if a.quick else gcfg.N_REPEATS)
    ks = [int(k) for k in a.ks.split(",")] if a.ks else ([10, 20, 30] if a.quick else list(gcfg.K_VALUES))
    ks = sorted({k for k in ks if 1 <= k < ds.n_bands})
    if not ks:
        raise DatasetError(f"no valid K: every K must be between 1 and {ds.n_bands - 1}")
    classifiers = [c.strip().upper() for c in a.classifiers.split(",")] if a.classifiers else list(gcfg.CLASSIFIERS)
    splits = make_splits(ds.y, ratio, repeats)
    root = Path(a.output) if a.output else (Path(gcfg.OUTPUT_ROOT) if gcfg.OUTPUT_ROOT else PACKAGE_ROOT / "outputs")
    root = root / ds.dataset_id
    ctx = SimpleNamespace(ds=ds, X_lab=ds.X[ds.labeled_idx], y=ds.y, splits=splits, ks=ks, ratio=ratio,
                          repeats=repeats, classifiers=classifiers, root=root)
    protocol = {"train_ratio_per_class": ratio, "min_train_per_class": gcfg.MIN_TRAIN_PER_CLASS,
                "repeats": repeats, "seeds": [gcfg.RANDOM_SEED + r for r in range(repeats)],
                "K_values": ks, "classifiers": classifiers, "knn_k": gcfg.KNN_NEIGHBORS, "rf_trees": gcfg.RF_TREES,
                "svm_C_grid": gcfg.SVM_C_GRID, "svm_gamma_grid": gcfg.SVM_GAMMA_GRID,
                "svm_cv_folds": gcfg.SVM_CV_FOLDS, "sampling": "random, class-stratified, no spatial constraint"}
    ctx.protocol = protocol
    ctx.signature = hashlib.sha1(json.dumps({"p": protocol, "shape": ds.cube.shape, "n": int(len(ds.y))},
                                            sort_keys=True, default=str).encode()).hexdigest()[:12]
    root.mkdir(parents=True, exist_ok=True)
    save_json({"dataset": ds.summary(), "protocol": protocol,
               "split_sizes_rep0": describe_splits(ds.y, splits)}, root / "dataset_and_protocol.json")
    log.info(f"Dataset {ds.dataset_id}: {ds.cube.shape[0]}x{ds.cube.shape[1]} px, {ds.n_bands} bands, "
             f"{len(ds.y):,} labelled pixels in {len(ds.classes)} classes ({ds.read_info})")
    log.info(f"Protocol: {100 * ratio:g}% of each class for training (random, stratified), {repeats} repetitions, "
             f"K = {ks}, classifiers {classifiers}")
    return ctx


# ---------------------------------------------------------------------------------------------- evaluation
def _rows(algo, display, K, rep, res, sel_seconds, bands=None):
    out = []
    for clf, s in res.items():
        r = {"algorithm": algo, "display": display, "K": K, "repeat": rep, "classifier": clf,
             "OA": s["OA"], "AA": s["AA"], "Kappa": s["Kappa"], "selection_seconds": sel_seconds}
        if "svm_params" in s:
            r["svm_C"], r["svm_gamma"] = s["svm_params"]["C"], s["svm_params"]["gamma"]
        if bands is not None:
            r["bands"] = " ".join(map(str, bands))
        out.append(r)
    return out


def summarise(df):
    g = df.groupby(["algorithm", "display", "K", "classifier"], sort=False)
    s = g[METRICS].agg(["mean", "std"])
    s.columns = [f"{m}_{f}" for m, f in s.columns]
    s = s.reset_index()
    s["selection_seconds_mean"] = g["selection_seconds"].mean().values
    return s


def run_baseline(ctx, log):
    """All-bands reference, cached per protocol signature."""
    out = ctx.root / "all_bands"
    f = out / "metrics_per_run.csv"
    sig = out / "signature.txt"
    if f.exists() and sig.exists() and sig.read_text().strip() == ctx.signature:
        log.info("All-bands baseline: cached result reused")
        return pd.read_csv(f)
    log.info(f"All-bands baseline ({ctx.ds.n_bands} bands) ...")
    rows = []
    for r, split in enumerate(ctx.splits):
        res = evaluate_subset(ctx.X_lab, ctx.y, range(ctx.ds.n_bands), split, ctx.classifiers, seed=r)
        rows += _rows("all_bands", "All bands", ctx.ds.n_bands, r, res, 0.0)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    summarise(df).to_csv(out / "metrics_summary.csv", index=False)
    sig.write_text(ctx.signature)
    return df


def run_algorithm(module, ctx, log, options, baseline=None):
    name = module.NAME
    out = ctx.root / name
    for sub in ("selection", "metrics", "graphs", "training"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    alog = get_logger(f"kbs.{name}", out / "run.log")
    t_all = time.perf_counter()
    state = module.prepare(ctx, out, alog, options) if hasattr(module, "prepare") else None
    supervised = module.uses_labels(options)
    rows, sel_rows, hist = [], [], []

    if not supervised:
        # unsupervised: ONE selection per K on the whole image, evaluated on every random split
        for K in ctx.ks:
            t0 = time.perf_counter()
            sel = module.select(ctx, K, state, None, out, alog, options)
            secs = time.perf_counter() - t0
            bands = [int(b) for b in sel["bands"]]
            alog.info(f"K={K:3d}: bands {bands} ({secs:.1f} s)")
            sel_rows.append({"K": K, "repeat": "all", "bands": " ".join(map(str, bands)),
                             "band_names": " ".join(ctx.ds.band_names[b] for b in bands),
                             "selection_seconds": secs, **sel.get("extra", {})})
            hist += [{"K": K, "repeat": 0, **h} for h in sel.get("history", [])]
            for r, split in enumerate(ctx.splits):
                res = evaluate_subset(ctx.X_lab, ctx.y, bands, split, ctx.classifiers, seed=r)
                rows += _rows(name, module.DISPLAY, K, r, res, secs)
            _log_k(alog, rows, K)
    else:
        # supervised: selection is learned from the TRAINING pixels of each split, evaluated on its test pixels
        for r, split in enumerate(ctx.splits):
            for K in ctx.ks:
                t0 = time.perf_counter()
                sel = module.select(ctx, K, state, split[0], out, alog, options)
                secs = time.perf_counter() - t0
                bands = [int(b) for b in sel["bands"]]
                sel_rows.append({"K": K, "repeat": r, "bands": " ".join(map(str, bands)),
                                 "band_names": " ".join(ctx.ds.band_names[b] for b in bands),
                                 "selection_seconds": secs, **sel.get("extra", {})})
                hist += [{"K": K, "repeat": r, **h} for h in sel.get("history", [])]
                res = evaluate_subset(ctx.X_lab, ctx.y, bands, split, ctx.classifiers, seed=r)
                rows += _rows(name, module.DISPLAY, K, r, res, secs, bands)
            alog.info(f"repeat {r + 1}/{len(ctx.splits)} done")
        for K in ctx.ks:
            _log_k(alog, rows, K)

    df = pd.DataFrame(rows)
    summary = summarise(df)
    sel_df = pd.DataFrame(sel_rows)
    df.to_csv(out / "metrics" / "metrics_per_run.csv", index=False)
    summary.to_csv(out / "metrics" / "metrics_summary.csv", index=False)
    sel_df.to_csv(out / "selection" / "selected_bands.csv", index=False)
    save_json({str(k): [int(b) for b in sel_df[sel_df["K"] == k]["bands"].iloc[0].split()] for k in ctx.ks},
              out / "selection" / "selected_bands_repeat0.json")
    if hist:
        hdf = pd.DataFrame(hist)
        hdf.to_csv(out / "training" / "training_history.csv", index=False)
        hcols = getattr(module, "HISTORY_COLUMNS", [c for c in hdf.columns if c not in ("K", "repeat", "step")])
        viz.history(hdf[hdf["repeat"] == 0], hcols, out / "graphs" / "training_history.png",
                    f"{module.DISPLAY}: training", x=getattr(module, "HISTORY_X", "step"))
    base_sum = summarise(baseline) if baseline is not None else None
    for m in METRICS:
        viz.metric_vs_k(summary, m, out / "graphs" / f"{m}_vs_K.png", f"{module.DISPLAY}: {m} vs K",
                        baseline=base_sum)
    first = sel_df.drop_duplicates("K")
    viz.selected_bands_on_spectrum(ctx.ds.X, {int(k): [int(b) for b in s.split()] for k, s in
                                              zip(first["K"], first["bands"])}, ctx.ds.band_names,
                                   out / "graphs" / "selected_bands.png", f"{module.DISPLAY}: selected bands")
    total = time.perf_counter() - t_all
    _report(module, ctx, summary, sel_df, base_sum, out / "metrics_report.txt", total, supervised, options)
    save_json({"algorithm": name, "display": module.DISPLAY, "family": module.FAMILY, "paradigm": module.PARADIGM,
               "selection_uses_labels": supervised, "options": options, "protocol": ctx.protocol,
               "total_seconds": total, "summary": summary.to_dict("records")}, out / "metrics.json")
    alog.info(f"{module.DISPLAY} finished in {total:.1f} s -> {out}")
    return {"algorithm": name, "display": module.DISPLAY, "status": "ok", "df": df, "summary": summary,
            "selection": sel_df, "total_seconds": total, "output_dir": out}


def _log_k(log, rows, K):
    d = pd.DataFrame([r for r in rows if r["K"] == K])
    parts = [f"{c} OA {100 * g['OA'].mean():.2f}+-{100 * g['OA'].std():.2f}" for c, g in d.groupby("classifier")]
    log.info(f"K={K:3d}: " + " | ".join(parts))


def _report(module, ctx, summary, sel_df, base_sum, path, total, supervised, options):
    lines = [f"{module.DISPLAY} ({module.FAMILY}; {module.PARADIGM})",
             f"dataset {ctx.ds.dataset_id}: {ctx.ds.n_bands} bands, {len(ctx.y):,} labelled pixels",
             f"protocol: {100 * ctx.ratio:g}% per class training, random stratified, {ctx.repeats} repeats",
             f"selection uses labels: {supervised}", f"options: {options}", f"total time {total:.1f} s", ""]
    for clf in ctx.classifiers:
        lines.append(f"--- {clf} (mean +- std over repeats, %) ---")
        lines.append(f"{'K':>4} {'OA':>14} {'AA':>14} {'Kappa':>14}")
        for _, r in summary[summary["classifier"] == clf].iterrows():
            lines.append(f"{int(r['K']):4d} " + " ".join(f"{100 * r[m + '_mean']:7.2f}+-{100 * r[m + '_std']:5.2f}"
                                                         for m in METRICS))
        if base_sum is not None:
            b = base_sum[base_sum["classifier"] == clf]
            if len(b):
                lines.append("all  " + " ".join(f"{100 * b[m + '_mean'].iloc[0]:7.2f}+-{100 * b[m + '_std'].iloc[0]:5.2f}"
                                                for m in METRICS) + f"   ({ctx.ds.n_bands} bands)")
        lines.append("")
    lines.append("selected bands (0-based indices; repeat 0 for supervised selection):")
    for _, r in sel_df.drop_duplicates("K").iterrows():
        lines.append(f"  K={int(r['K'])}: {r['bands']}")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def run_single(module, description):
    a = build_parser(description).parse_args()
    log = get_logger(f"kbs.main.{module.NAME}")
    try:
        ctx = prepare_context(a, log)
    except (DatasetError, FileNotFoundError) as e:
        log.error(str(e))
        return 2
    base = None if a.no_baseline else run_baseline(ctx, log)
    run_algorithm(module, ctx, log, options_from_args(a), base)
    return 0
