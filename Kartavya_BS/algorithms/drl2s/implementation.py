"""
Two-stage unsupervised band selection with deep reinforcement learning (Guo et al., Remote Sens. 2025).

STAGE 1 - SNR pre-filter (removes noisy bands)
    for every band:
        edges = Canny(band); split the band into m x m blocks; drop blocks that contain an edge
        LSD   = standard deviation of every remaining block
        noise = mean of the LSD values that fall in the most populated of LSD_BINS equal-width intervals
        SNR   = 10 * log10(mean(band) / noise)                                  [dB]
    keep the bands with SNR >= mean SNR  ->  candidate set B (n bands)

STAGE 2 - band selection as a Markov decision process, solved with Soft Actor-Critic (discrete actions)
    state   s_t  : binary vector of length n (1 = band already selected)
    action  a_t  : one band that is not yet selected (selected bands are masked out)
    s_{t+1} = s_t + e(a_t)        (deterministic)
    reward  r_t  = beta * (OIF(s_{t+1}) - OIF(s_t))
                   OIF(S) = sum_{i in S} sigma_i / sum_{i<j in S} |r_ij|   (Optimum Index Factor, Chavez 1982)
                   -> high band standard deviation, low inter-band correlation; OIF of < 2 bands := 0
    episode      : K actions; return = beta * OIF(final subset)
    agent        : actor pi(a|s) (masked softmax), two Q critics + two target critics, automatic entropy
                   temperature alpha (target entropy = -n, as in the paper)
    result       : greedy rollout of the trained actor -> K bands -> mapped back to original band indices
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ============================================================================== stage 1
def band_snr(band, block, sigma, bins):
    from skimage.feature import canny
    b = band.astype(np.float64)
    lo, hi = np.nanmin(b), np.nanmax(b)
    scaled = (b - lo) / (hi - lo) if hi > lo else np.zeros_like(b)
    edges = canny(scaled, sigma=sigma)
    H, W = b.shape
    h, w = (H // block) * block, (W // block) * block
    if h == 0 or w == 0:
        return np.nan, 0
    bb = b[:h, :w].reshape(h // block, block, w // block, block).swapaxes(1, 2).reshape(-1, block * block)
    ee = edges[:h, :w].reshape(h // block, block, w // block, block).swapaxes(1, 2).reshape(-1, block * block)
    keep = ~ee.any(1)
    if keep.sum() < 3:                                   # almost everything is edge: use all blocks
        keep[:] = True
    lsd = bb[keep].std(1)
    if np.all(lsd == lsd[0]):
        noise = lsd[0]
    else:
        counts, edges_ = np.histogram(lsd, bins=bins)
        i = int(np.argmax(counts))
        sel = (lsd >= edges_[i]) & (lsd <= edges_[i + 1])
        noise = lsd[sel].mean()
    signal = b.mean()
    if noise <= 0 or signal <= 0:
        return np.nan, int(keep.sum())
    return 10 * np.log10(signal / noise), int(keep.sum())


def snr_prefilter(raw_cube, norm_cube, cfg, k_max, log=None):
    """Returns (candidate band indices, table of per-band SNR)."""
    C = raw_cube.shape[2]
    use = raw_cube
    if np.nanmin(raw_cube) <= 0:                         # SNR needs a positive signal level
        use = norm_cube.astype(np.float64) + 1e-3
        if log:
            log.info("stage 1: data contain values <= 0, SNR computed on the min-max scaled cube (+1e-3)")
    rows = []
    for c in range(C):
        snr, nblk = band_snr(use[..., c], cfg.BLOCK_SIZE, cfg.CANNY_SIGMA, cfg.LSD_BINS)
        rows.append({"band": c, "snr_db": snr, "homogeneous_blocks": nblk})
    snr = np.array([r["snr_db"] for r in rows], dtype=float)
    finite = np.isfinite(snr)
    thr = np.nanmean(snr) if finite.any() else -np.inf
    keep = np.flatnonzero(finite & (snr >= thr))
    need = int(min(C, np.ceil(cfg.MIN_CANDIDATES_FACTOR * k_max)))
    added = []
    if len(keep) < need:
        order = [int(b) for b in np.argsort(-np.nan_to_num(snr, nan=-1e9)) if b not in set(keep)]
        added = order[:need - len(keep)]
        keep = np.sort(np.concatenate([keep, added]).astype(int))
    for r in rows:
        r["kept"] = int(r["band"] in set(keep.tolist()))
        r["added_back"] = int(r["band"] in set(added))
    if log:
        log.info(f"stage 1: mean SNR {thr:.2f} dB; {len(keep)}/{C} bands kept"
                 + (f" ({len(added)} added back so that >= {need} candidates remain)" if added else ""))
    return keep, rows, float(thr)


# ============================================================================== OIF environment
class OIFEnv:
    def __init__(self, X, beta):
        Xc = X - X.mean(0)
        self.sigma = X.std(0)
        cov = (Xc.T @ Xc) / len(X)
        d = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
        self.abs_r = np.abs(cov / np.outer(d, d))
        np.fill_diagonal(self.abs_r, 0.0)
        self.n = X.shape[1]
        self.beta = beta

    def oif(self, sel):
        sel = list(sel)
        if len(sel) < 2:
            return 0.0
        num = self.sigma[sel].sum()
        den = self.abs_r[np.ix_(sel, sel)].sum() / 2.0
        return float(num / max(den, 1e-12))

    def step_reward(self, sel_before, action):
        return self.beta * (self.oif(sel_before + [action]) - self.oif(sel_before))


# ============================================================================== SAC (discrete)
def _net(n_in, n_out, hidden):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


class DiscreteSAC:
    def __init__(self, n, cfg, device, target_entropy):
        self.n, self.cfg, self.device = n, cfg, device
        self.actor = _net(n, n, cfg.HIDDEN).to(device)
        self.q1, self.q2 = _net(n, n, cfg.HIDDEN).to(device), _net(n, n, cfg.HIDDEN).to(device)
        self.q1_t, self.q2_t = _net(n, n, cfg.HIDDEN).to(device), _net(n, n, cfg.HIDDEN).to(device)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.ACTOR_LR)
        self.opt_q = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=cfg.CRITIC_LR)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.ALPHA_LR)
        self.target_entropy = target_entropy

    def policy(self, s):
        """probabilities and log-probabilities with already selected bands masked out."""
        logits = self.actor(s).masked_fill(s > 0.5, -1e9)
        p = F.softmax(logits, -1)
        logp = torch.log(p.clamp_min(1e-12)) * (s < 0.5)
        return p, logp

    @torch.no_grad()
    def act(self, state, greedy=False):
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device)[None]
        p, _ = self.policy(s)
        if greedy:
            return int(p.argmax(-1))
        return int(torch.multinomial(p, 1))

    def update(self, batch):
        s, a, r, s2, done = batch
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            p2, logp2 = self.policy(s2)
            qmin_t = torch.min(self.q1_t(s2), self.q2_t(s2))
            v2 = (p2 * (qmin_t - alpha * logp2)).sum(-1)
            y = r + self.cfg.GAMMA * (1 - done) * v2
        q1 = self.q1(s).gather(1, a[:, None]).squeeze(1)
        q2 = self.q2(s).gather(1, a[:, None]).squeeze(1)
        loss_q = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.opt_q.zero_grad()
        loss_q.backward()
        self.opt_q.step()

        p, logp = self.policy(s)
        with torch.no_grad():
            qmin = torch.min(self.q1(s), self.q2(s))
        loss_pi = (p * (alpha * logp - qmin)).sum(-1).mean()
        self.opt_actor.zero_grad()
        loss_pi.backward()
        self.opt_actor.step()

        neg_entropy = (p.detach() * logp.detach()).sum(-1)
        loss_alpha = -(self.log_alpha * (neg_entropy + self.target_entropy)).mean()
        self.opt_alpha.zero_grad()
        loss_alpha.backward()
        self.opt_alpha.step()

        with torch.no_grad():
            for net, tgt in ((self.q1, self.q1_t), (self.q2, self.q2_t)):
                for w, wt in zip(net.parameters(), tgt.parameters()):
                    wt.mul_(1 - self.cfg.TAU).add_(self.cfg.TAU * w)
        return float(loss_q), float(loss_pi), self.log_alpha.exp().item()


class Replay:
    def __init__(self, n, size, device):
        self.s = np.zeros((size, n), np.float32)
        self.s2 = np.zeros((size, n), np.float32)
        self.a = np.zeros(size, np.int64)
        self.r = np.zeros(size, np.float32)
        self.d = np.zeros(size, np.float32)
        self.size, self.i, self.full, self.device = size, 0, False, device

    def add(self, s, a, r, s2, d):
        self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i], self.d[self.i] = s, a, r, s2, d
        self.i = (self.i + 1) % self.size
        self.full = self.full or self.i == 0

    def __len__(self):
        return self.size if self.full else self.i

    def sample(self, bs, rng):
        idx = rng.integers(0, len(self), bs)
        t = lambda x, dt=torch.float32: torch.as_tensor(x[idx], dtype=dt, device=self.device)  # noqa: E731
        return t(self.s), t(self.a, torch.long), t(self.r), t(self.s2), t(self.d)


def train_agent(env, K, cfg, episodes, warmup, device, seed=0, log=None):
    """Train SAC to pick K of env.n bands. Returns (bands in candidate indexing, history, info)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = env.n
    te = -float(n) if cfg.TARGET_ENTROPY == "paper" else float(cfg.TARGET_ENTROPY)
    agent = DiscreteSAC(n, cfg, device, te)
    buf = Replay(n, cfg.BUFFER_SIZE, device)
    history, steps = [], 0
    best = (-np.inf, None)
    lq = lpi = np.nan
    for ep in range(episodes):
        state = np.zeros(n, np.float32)
        sel = []
        for t in range(K):
            if steps < warmup:
                a = int(rng.choice(np.flatnonzero(state < 0.5)))
            else:
                a = agent.act(state)
            r = env.step_reward(sel, a)
            s2 = state.copy()
            s2[a] = 1.0
            done = float(t == K - 1)
            buf.add(state, a, r, s2, done)
            state, sel = s2, sel + [a]
            steps += 1
            if steps >= warmup and len(buf) >= cfg.BATCH_SIZE:
                for _ in range(cfg.UPDATES_PER_STEP):
                    lq, lpi, _ = agent.update(buf.sample(cfg.BATCH_SIZE, rng))
        oif = env.oif(sel)
        if oif > best[0]:
            best = (oif, list(sel))
        history.append({"episode": ep, "episode_return": env.beta * oif, "OIF": oif,
                        "alpha": agent.log_alpha.exp().item(), "critic_loss": lq, "actor_loss": lpi})
    state, greedy = np.zeros(n, np.float32), []
    for _ in range(K):
        a = agent.act(state, greedy=True)
        greedy.append(a)
        state[a] = 1.0
    info = {"greedy_OIF": env.oif(greedy), "best_episode_OIF": best[0], "env_steps": steps}
    chosen = greedy if cfg.FINAL_POLICY == "greedy" else best[1]
    return chosen, history, info, agent
