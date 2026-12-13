"""
CHBS family - learnable band-selection layers (PyTorch).

ConcreteSelector (Abid et al. 2019; CHBS in Zimmer et al.)
    K selector neurons, each with a logit vector alpha_k over the C bands.
    Training:  m_k = softmax((alpha_k + g) / T),  g ~ Gumbel(0, 1)     (a relaxed one-hot choice of one band)
               z_k = <m_k, x>                                         (the "selected band" k of pixel x)
    T is annealed from T0 to T_END, so every m_k becomes (almost) one-hot.
    After training: band_k = argmax(alpha_k); duplicates are resolved greedily (next most probable unused band),
    so exactly K DIFFERENT original bands are returned.

HardConcreteGates (Louizos et al. 2018; the l0 gates behind EHBS in Zimmer et al.)
    One gate per band:  s = sigmoid((log u - log(1-u) + log_alpha) / beta),  u ~ U(0, 1)
                        z = clamp(s * (zeta - gamma) + gamma, 0, 1)           (exact 0 / 1 values possible)
    Gated pixel x * z;  E[number of open gates] = sum sigmoid(log_alpha - beta * log(-gamma / zeta)).
    A penalty (E[open gates] - K)^2 / C drives the expected count to K; the K bands with the largest
    log_alpha are returned.

Heads
    unsupervised : decoder MLP that reconstructs all C bands  -> loss = MSE(x_hat, x)
    supervised   : classifier MLP                              -> loss = cross-entropy
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class ConcreteSelector(nn.Module):
    def __init__(self, n_bands, k):
        super().__init__()
        self.logits = nn.Parameter(torch.randn(k, n_bands) * 0.01)
        self.k, self.n_bands = k, n_bands

    def forward(self, x, temperature):
        if self.training:
            u = torch.rand_like(self.logits).clamp_(1e-10, 1 - 1e-10)
            g = -torch.log(-torch.log(u))
            m = F.softmax((self.logits + g) / temperature, dim=1)
        else:
            m = F.one_hot(self.logits.argmax(1), self.n_bands).float()
        return x @ m.t()

    def probabilities(self):
        return F.softmax(self.logits, dim=1)

    @torch.no_grad()
    def mean_max_probability(self):
        return float(self.probabilities().max(1).values.mean())

    def selected(self):
        """Exactly K distinct bands: rows with the most confident choice pick first."""
        p = self.probabilities().detach().cpu().numpy()
        order = np.argsort(-p.max(1))
        used, out = set(), [None] * self.k
        for r in order:
            for b in np.argsort(-p[r]):
                if int(b) not in used:
                    out[r] = int(b)
                    used.add(int(b))
                    break
        n_dupes = self.k - len(set(int(b) for b in p.argmax(1)))
        return out, n_dupes


class HardConcreteGates(nn.Module):
    def __init__(self, n_bands, k, beta, gamma, zeta):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(n_bands) + math.log(k / max(n_bands - k, 1)))
        self.k, self.beta, self.gamma, self.zeta = k, beta, gamma, zeta

    def forward(self, x, temperature=None):
        if self.training:
            u = torch.rand_like(self.log_alpha).clamp_(1e-6, 1 - 1e-6)
            s = torch.sigmoid((torch.log(u) - torch.log(1 - u) + self.log_alpha) / self.beta)
        else:
            s = torch.sigmoid(self.log_alpha)
        z = (s * (self.zeta - self.gamma) + self.gamma).clamp(0, 1)
        if not self.training:                                   # deterministic: keep exactly the top-K gates
            keep = torch.zeros_like(z)
            keep[torch.topk(self.log_alpha, self.k).indices] = 1.0
            z = keep
        return x * z

    def expected_open(self):
        return torch.sigmoid(self.log_alpha - self.beta * math.log(-self.gamma / self.zeta)).sum()

    def selected(self):
        return sorted(int(b) for b in torch.topk(self.log_alpha, self.k).indices.cpu()), 0

    @torch.no_grad()
    def mean_max_probability(self):
        """mean P(open) of the K kept gates (reported only; the gates are not pushed to exactly 0/1)."""
        p = torch.sigmoid(self.log_alpha)
        return float(torch.topk(p, self.k).values.mean())

    @torch.no_grad()
    def separation(self):
        """gap between the weakest kept gate and the strongest dropped gate (in P(open))."""
        p = torch.sort(torch.sigmoid(self.log_alpha), descending=True).values
        return float(p[self.k - 1] - p[self.k]) if self.k < len(p) else 1.0


def mlp(sizes, dropout=0.0):
    layers = []
    for i in range(len(sizes) - 2):
        layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.LeakyReLU(0.2)]
        if dropout:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class BandSelectionNet(nn.Module):
    """selector  ->  head (decoder or classifier)."""

    def __init__(self, n_bands, k, out_dim, selector, hidden, dropout, hc):
        super().__init__()
        if selector == "concrete":
            self.selector = ConcreteSelector(n_bands, k)
            head_in = k
        elif selector == "hard_concrete":
            self.selector = HardConcreteGates(n_bands, k, *hc)
            head_in = n_bands
        else:
            raise ValueError(f"unknown selector {selector}")
        self.head = mlp([head_in, *hidden, out_dim], dropout)

    def forward(self, x, temperature):
        return self.head(self.selector(x, temperature))


def train_selector(X, k, mode, selector, cfg, steps, y=None, n_classes=None, device="cpu", seed=0):
    """
    X : (N, C) float32 pixels in [0, 1];  y : (N,) class indices 0..n_classes-1 (supervised only)
    Returns (bands, history, info)
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, c = X.shape
    out_dim = c if mode == "unsupervised" else n_classes
    net = BandSelectionNet(c, k, out_dim, selector, cfg.HIDDEN, cfg.DROPOUT if mode == "supervised" else 0.0,
                           (cfg.HC_BETA, cfg.HC_GAMMA, cfg.HC_ZETA)).to(device)
    opt = torch.optim.Adam([{"params": net.selector.parameters(), "lr": cfg.SELECTOR_LR},
                            {"params": net.head.parameters(), "lr": cfg.LEARNING_RATE}])
    Xt = torch.as_tensor(X, dtype=torch.float32, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device) if y is not None else None
    history = []
    net.train()
    for t in range(steps):
        T = cfg.T0 * (cfg.T_END / cfg.T0) ** (t / max(steps - 1, 1))
        idx = torch.as_tensor(rng.integers(0, n, min(cfg.BATCH_SIZE, n)), device=device)
        xb = Xt[idx]
        out = net(xb, T)
        loss = F.mse_loss(out, xb) if mode == "unsupervised" else F.cross_entropy(out, yt[idx])
        task = loss.item()
        if selector == "hard_concrete":
            loss = loss + cfg.HC_LAMBDA * (net.selector.expected_open() - k) ** 2 / c
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t % cfg.LOG_EVERY == 0 or t == steps - 1:
            row = {"step": t, "loss": task, "temperature": T,
                   "mean_max_prob": net.selector.mean_max_probability()}
            if selector == "hard_concrete":
                row["expected_open_gates"] = float(net.selector.expected_open())
            history.append(row)
    bands, n_dupes = net.selector.selected()
    net.eval()
    with torch.no_grad():                                   # loss with the HARD selection on all pixels used
        tot = 0.0
        for s in range(0, n, 8192):
            xb = Xt[s:s + 8192]
            out = net(xb, cfg.T_END)
            tot += float(F.mse_loss(out, xb, reduction="sum") if mode == "unsupervised"
                         else F.cross_entropy(out, yt[s:s + 8192], reduction="sum"))
        final = tot / (n * (c if mode == "unsupervised" else 1))
    mmp = net.selector.mean_max_probability()
    info = {"final_hard_loss": final, "duplicate_argmax_resolved": n_dupes, "final_mean_max_prob": mmp,
            "converged": bool(mmp >= cfg.CONVERGENCE_TARGET) if selector == "concrete" else None}
    if selector == "hard_concrete":
        info["gate_separation"] = net.selector.separation()
    return bands, history, info
