"""CHBS family wired into the common pipeline."""
import numpy as np

from algorithms.chbs import config as cfg
from algorithms.chbs.implementation import train_selector
from common.utils import resolve_device

NAME = "chbs"
DISPLAY = "CHBS (Concrete selector)"
FAMILY = "deep learning - differentiable (embedded) band selection"
PARADIGM = "unsupervised (Concrete autoencoder) or supervised (CHBS) - see config.MODE"
HISTORY_COLUMNS = ["loss", "temperature", "mean_max_prob", "expected_open_gates"]


def _mode(options):
    return (options or {}).get("chbs_mode") or cfg.MODE


def _selector(options):
    return (options or {}).get("chbs_selector") or cfg.SELECTOR


def uses_labels(options):
    return _mode(options) == "supervised"


def prepare(ctx, out_dir, log, options):
    mode, sel = _mode(options), _selector(options)
    device = resolve_device((options or {}).get("device", "auto"))
    X = ctx.ds.X
    if mode == "unsupervised" and len(X) > cfg.MAX_PIXELS_UNSUPERVISED:
        rng = np.random.default_rng(cfg.SEED)
        X = X[np.sort(rng.choice(len(X), cfg.MAX_PIXELS_UNSUPERVISED, replace=False))]
    src = (f"{len(X):,} image pixels, no labels" if mode == "unsupervised"
           else "training pixels of each random split (labels used)")
    log.info(f"CHBS: mode={mode}, selector={sel}, device={device}, trained on {src}")
    return {"X": X, "device": device, "mode": mode, "selector": sel}


def select(ctx, K, state, train_idx, out_dir, log, options):
    quick = (options or {}).get("quick")
    if state["mode"] == "unsupervised":
        steps = cfg.QUICK_STEPS if quick else cfg.STEPS_UNSUPERVISED
        bands, hist, info = train_selector(state["X"], K, "unsupervised", state["selector"], cfg, steps,
                                           device=state["device"], seed=cfg.SEED + K)
    else:
        steps = cfg.QUICK_STEPS if quick else cfg.STEPS_SUPERVISED
        X = ctx.X_lab[train_idx]
        classes, y = np.unique(ctx.y[train_idx], return_inverse=True)
        bands, hist, info = train_selector(X, K, "supervised", state["selector"], cfg, steps, y=y,
                                           n_classes=len(classes), device=state["device"], seed=cfg.SEED + K)
    if info["converged"] is False:
        log.warning(f"K={K}: selector not fully converged (mean max probability {info['final_mean_max_prob']:.3f} "
                    f"< {cfg.CONVERGENCE_TARGET}); consider more steps in algorithms/chbs/config.py")
    return {"bands": bands, "history": hist, "extra": info}
