"""
Run BOTH band-selection algorithms on one dataset under one protocol and compare them.

  1. the cube and its ground truth are loaded ONCE; N_REPEATS random class-stratified splits of the
     labelled pixels are drawn ONCE (identical for every algorithm)
  2. the all-bands reference is evaluated on those splits
  3. each algorithm selects K bands for every K and is evaluated on the same splits (SVM / KNN / RF; OA, AA, Kappa)
  4. outputs/<dataset>/comparison/ receives comparison.csv, table_K30.csv, paired_tests.csv, band_overlap.csv,
     graphs/ and final_report.txt
A failing algorithm is logged and the other one still runs.
"""
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from algorithms import discover  # noqa: E402
from common import comparison  # noqa: E402
from common.data_loader import DatasetError  # noqa: E402
from common.pipeline import build_parser, options_from_args, prepare_context, run_algorithm, run_baseline  # noqa: E402
from common.utils import get_logger  # noqa: E402


def main():
    a = build_parser("Run CHBS and two-stage DRL band selection and compare them", with_only=True).parse_args()
    log = get_logger("kbs.run_all")
    try:
        ctx = prepare_context(a, log)
    except (DatasetError, FileNotFoundError) as e:
        log.error(str(e))
        return 2
    cmp_dir = ctx.root / "comparison"
    if cmp_dir.exists():
        shutil.rmtree(cmp_dir)
    log = get_logger("kbs.run_all", cmp_dir / "run_all.log")
    options = options_from_args(a)
    only = [s.strip() for s in a.only.split(",")] if a.only else None
    t0 = time.perf_counter()
    baseline = None if a.no_baseline else run_baseline(ctx, log)
    results = []
    algos = discover(only, log)
    for i, (name, module, err) in enumerate(algos, 1):
        log.info(f"[{i}/{len(algos)}] ===================== {name.upper()} =====================")
        if module is None:
            results.append({"algorithm": name, "display": name, "status": "failed", "error_short": err})
            continue
        try:
            results.append(run_algorithm(module, ctx, log, options, baseline))
        except Exception as e:
            tb = traceback.format_exc()
            log.error(f"{module.DISPLAY} FAILED: {type(e).__name__}: {e}")
            cmp_dir.mkdir(parents=True, exist_ok=True)
            (cmp_dir / f"error_{name}.txt").write_text(tb, encoding="utf-8")
            results.append({"algorithm": name, "display": module.DISPLAY, "status": "failed",
                             "error_short": f"{type(e).__name__}: {e}"})
    comparison.build(results, ctx, baseline, cmp_dir, log)
    log.info(f"Finished in {time.perf_counter() - t0:.0f} s. Report: {cmp_dir / 'final_report.txt'}")
    failed = [r for r in results if r["status"] != "ok"]
    return 0 if len(failed) < len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
