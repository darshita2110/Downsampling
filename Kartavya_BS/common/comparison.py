"""Side-by-side comparison of the algorithms that ran on one dataset (identical splits and classifiers)."""
import numpy as np
import pandas as pd
from scipy import stats

from common import config as gcfg
from common import visualization as viz
from common.pipeline import METRICS, summarise
from common.utils import save_json


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def build(results, ctx, baseline, out, log):
    out.mkdir(parents=True, exist_ok=True)
    ok = [r for r in results if r["status"] == "ok"]
    if not ok:
        (out / "final_report.txt").write_text("No algorithm finished successfully.\n", encoding="utf-8")
        return {}
    runs = pd.concat([r["df"] for r in ok], ignore_index=True)
    summary = summarise(runs)
    base_sum = summarise(baseline) if baseline is not None else None
    full = pd.concat([summary, base_sum], ignore_index=True) if base_sum is not None else summary
    full.to_csv(out / "comparison.csv", index=False)
    runs.to_csv(out / "comparison_per_run.csv", index=False)
    for m in METRICS:
        viz.metric_vs_k(summary, m, out / "graphs" / f"{m}_vs_K.png", f"{m} vs number of bands", base_sum)

    main_k = min(ctx.ks, key=lambda k: abs(k - gcfg.MAIN_K))
    table = full[(full["K"] == main_k) | (full["algorithm"] == "all_bands")].copy()
    for m in METRICS:
        table[m] = [f"{100 * a:.2f} +- {100 * b:.2f}" for a, b in zip(table[f"{m}_mean"], table[f"{m}_std"])]
    table[["display", "K", "classifier", *METRICS]].to_csv(out / f"table_K{main_k}.csv", index=False)

    # paired tests over the repeats (same random splits for every algorithm)
    tests = []
    if len(ok) == 2:
        a, b = ok
        for K in ctx.ks:
            for clf in ctx.classifiers:
                for m in METRICS:
                    xa = a["df"].query("K == @K and classifier == @clf").sort_values("repeat")[m].values
                    xb = b["df"].query("K == @K and classifier == @clf").sort_values("repeat")[m].values
                    if len(xa) == len(xb) and len(xa) > 1 and not np.allclose(xa, xb):
                        t, p = stats.ttest_rel(xa, xb)
                    else:
                        t, p = np.nan, np.nan
                    tests.append({"K": K, "classifier": clf, "metric": m, f"{a['algorithm']}_mean": xa.mean(),
                                  f"{b['algorithm']}_mean": xb.mean(), "difference": xa.mean() - xb.mean(),
                                  "paired_t": t, "p_value": p})
        pd.DataFrame(tests).to_csv(out / "paired_tests.csv", index=False)

    # band overlap between the two methods (selection of repeat 0)
    overlap = None
    if len(ok) == 2:
        s0 = [r["selection"].drop_duplicates("K").set_index("K")["bands"] for r in ok]
        overlap = [_jaccard(s0[0][k].split(), s0[1][k].split()) for k in ctx.ks]
        pd.DataFrame({"K": ctx.ks, "jaccard": overlap}).to_csv(out / "band_overlap.csv", index=False)
        viz.overlap_heatmap(overlap, ctx.ks, out / "graphs" / "band_overlap.png",
                            f"Jaccard overlap of selected bands: {ok[0]['display']} vs {ok[1]['display']}")

    sel_time = summary.groupby("algorithm")["selection_seconds_mean"].mean()
    viz.bar(sel_time.values, list(sel_time.index), out / "graphs" / "selection_time.png",
            "Mean band-selection time per K", "seconds")

    lines = ["BAND SELECTION COMPARISON", "=" * 60,
             f"dataset: {ctx.ds.dataset_id} ({ctx.ds.n_bands} bands, {len(ctx.y):,} labelled pixels, "
             f"{len(ctx.ds.classes)} classes)",
             f"protocol: {100 * ctx.ratio:g}% of each class for training (random stratified), rest for testing, "
             f"{ctx.repeats} repetitions; classifiers {ctx.classifiers}; K = {ctx.ks}", ""]
    for r in results:
        lines.append(f"  {r['display']:32s} {r['status']}" +
                     (f"  ({r['total_seconds']:.0f} s total)" if r["status"] == "ok" else f"  {r.get('error_short')}"))
    lines += ["", f"--- headline table at K = {main_k} (mean +- std, %) ---"]
    for clf in ctx.classifiers:
        lines.append(f"[{clf}]")
        for _, row in table[table["classifier"] == clf].iterrows():
            lines.append(f"  {row['display']:32s} K={int(row['K']):3d}  OA {row['OA']:>15s}  AA {row['AA']:>15s}  "
                         f"Kappa {row['Kappa']:>15s}")
    lines += ["", "--- mean over all K (OA, %) ---"]
    for clf in ctx.classifiers:
        g = summary[summary["classifier"] == clf].groupby("display")["OA_mean"].mean() * 100
        lines.append(f"[{clf}] " + " | ".join(f"{d}: {v:.2f}" for d, v in g.items()))
    if tests:
        tdf = pd.DataFrame(tests)
        sig = tdf[(tdf["metric"] == "OA") & (tdf["p_value"] < 0.05)]
        a, b = ok[0]["display"], ok[1]["display"]
        lines += ["", "--- paired t-tests on OA over the repeats (p < 0.05) ---",
                  f"  {a} significantly better: {int((sig['difference'] > 0).sum())} of "
                  f"{int((tdf['metric'] == 'OA').sum())} (K, classifier) cases",
                  f"  {b} significantly better: {int((sig['difference'] < 0).sum())} cases"]
    if overlap is not None:
        lines += ["", "--- overlap of the selected bands (Jaccard, repeat 0) ---",
                  "  " + ", ".join(f"K={k}: {v:.2f}" for k, v in zip(ctx.ks, overlap))]
    lines += ["", "--- mean selection time per K ---"] + [f"  {k}: {v:.1f} s" for k, v in sel_time.items()]
    (out / "final_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    save_json({"main_k": main_k, "protocol": ctx.protocol, "summary": full.to_dict("records"),
               "band_overlap": overlap}, out / "comparison.json")
    log.info("\n" + "\n".join(lines))
    return {"main_k": main_k}
