"""Two-stage DRL band selection wired into the common pipeline."""
import numpy as np
import pandas as pd

from algorithms.drl2s import config as cfg
from algorithms.drl2s.implementation import OIFEnv, snr_prefilter, train_agent
from common.utils import resolve_device

NAME = "drl2s"
DISPLAY = "Two-stage DRL (SNR + SAC)"
FAMILY = "reinforcement learning - sequential band selection"
PARADIGM = "unsupervised"
HISTORY_COLUMNS = ["OIF", "alpha", "critic_loss"]
HISTORY_X = "episode"


def uses_labels(options):
    return False


def prepare(ctx, out_dir, log, options):
    ds = ctx.ds
    if cfg.RUN_STAGE1:
        cand, rows, thr = snr_prefilter(ds.raw, ds.cube, cfg, max(ctx.ks), log)
        pd.DataFrame(rows).to_csv(out_dir / "selection" / "stage1_snr.csv", index=False)
    else:
        cand, thr = np.arange(ds.n_bands), float("nan")
        log.info("stage 1 skipped (RUN_STAGE1 = False): all bands are candidates")
    device = resolve_device((options or {}).get("device", "auto"))
    env = OIFEnv(ds.X[:, cand].astype(np.float64), cfg.REWARD_BETA)
    log.info(f"stage 2: SAC on {len(cand)} candidate bands, device={device}, no labels used")
    state = {"candidates": cand, "env": env, "device": device, "snr_threshold": thr, "shared": None}
    if cfg.SHARE_POLICY_ACROSS_K:
        state["shared"] = _train(state, max(ctx.ks), options, log)
    return state


def _train(state, K, options, log):
    quick = (options or {}).get("quick")
    episodes = (options or {}).get("drl_episodes") or (cfg.QUICK_EPISODES if quick else cfg.EPISODES)
    warmup = cfg.QUICK_WARMUP if quick else cfg.WARMUP_STEPS
    return train_agent(state["env"], K, cfg, episodes, warmup, state["device"], seed=cfg.SEED + K, log=log)


def select(ctx, K, state, train_idx, out_dir, log, options):
    if state["shared"] is not None:
        chosen, hist, info, _ = state["shared"]
        chosen = chosen[:K]
        info = {**info, "shared_policy_prefix_of": len(state["shared"][0])}
    else:
        chosen, hist, info, _ = _train(state, K, options, log)
    bands = sorted(int(state["candidates"][c]) for c in chosen)
    info = {**info, "n_candidates_after_stage1": int(len(state["candidates"])),
            "OIF_selected": state["env"].oif(list(chosen))}
    return {"bands": bands, "history": hist if state["shared"] is None else [], "extra": info}
