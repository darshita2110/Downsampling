"""Algorithm registry: every sub-package with a pipeline.py is one band-selection algorithm."""
import importlib
import traceback

ALGORITHMS = ["chbs", "drl2s"]


def discover(only=None, log=None):
    names = [n for n in ALGORITHMS if not only or n in only]
    unknown = [n for n in (only or []) if n not in ALGORITHMS]
    if unknown and log:
        log.warning(f"unknown algorithm name(s) {unknown}; available: {ALGORITHMS}")
    out = []
    for n in names:
        try:
            out.append((n, importlib.import_module(f"algorithms.{n}.pipeline"), None))
        except Exception as e:                       # e.g. PyTorch missing
            if log:
                log.error(f"{n}: cannot be loaded: {e}")
                log.debug(traceback.format_exc())
            out.append((n, None, f"{type(e).__name__}: {e}"))
    return out
