"""Graphs shared by both algorithms and by the comparison."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import config as gcfg  # noqa: E402

COLORS = {"chbs": "#2a6fdb", "drl2s": "#e4572e", "all_bands": "#555555"}


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=gcfg.DPI)
    plt.close(fig)


def metric_vs_k(summary, metric, path, title, baseline=None):
    """summary: DataFrame with algorithm, display, K, classifier, <metric>_mean, <metric>_std."""
    clfs = list(dict.fromkeys(summary["classifier"]))
    fig, axes = plt.subplots(1, len(clfs), figsize=(4.6 * len(clfs), 3.8), squeeze=False)
    for ax, clf in zip(axes[0], clfs):
        for algo, g in summary[summary["classifier"] == clf].groupby("algorithm", sort=False):
            g = g.sort_values("K")
            ax.errorbar(g["K"], 100 * g[f"{metric}_mean"], yerr=100 * g[f"{metric}_std"], marker="o", ms=4,
                        capsize=3, label=g["display"].iloc[0], color=COLORS.get(algo))
        if baseline is not None:
            b = baseline[baseline["classifier"] == clf]
            if len(b):
                ax.axhline(100 * b[f"{metric}_mean"].iloc[0], ls="--", color=COLORS["all_bands"],
                           label=f"all {int(b['K'].iloc[0])} bands")
        ax.set_title(clf)
        ax.set_xlabel("number of selected bands K")
        ax.set_ylabel(f"{metric} (%)")
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8)
    fig.suptitle(title)
    _save(fig, path)


def selected_bands_on_spectrum(X, bands_by_k, band_names, path, title):
    mean = X.mean(0)
    std = X.std(0)
    ks = sorted(bands_by_k)
    fig, ax = plt.subplots(figsize=(10, 3.2 + 0.25 * len(ks)))
    x = np.arange(len(mean))
    ax.plot(x, mean, color="black", lw=1.2, label="mean spectrum (normalised)")
    ax.fill_between(x, mean - std, mean + std, color="gray", alpha=0.2)
    for i, k in enumerate(ks):
        b = bands_by_k[k]
        ax.scatter(b, np.full(len(b), -0.08 - 0.06 * i), s=10, label=f"K={k}")
    ax.set_xlabel("band index")
    ax.set_ylabel("reflectance (min-max scaled)")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=min(6, len(ks) + 1), loc="upper right")
    _save(fig, path)


def history(df, columns, path, title, x="step"):
    cols = [c for c in columns if c in df]
    fig, axes = plt.subplots(1, len(cols), figsize=(4.4 * len(cols), 3.2), squeeze=False)
    for ax, c in zip(axes[0], cols):
        for k, g in df.groupby("K"):
            ax.plot(g[x], g[c], lw=1, label=f"K={k}")
        ax.set_title(c)
        ax.set_xlabel(x)
        ax.grid(alpha=0.3)
    axes[0][-1].legend(fontsize=7)
    fig.suptitle(title)
    _save(fig, path)


def bar(values, labels, path, title, ylabel):
    fig, ax = plt.subplots(figsize=(max(4, 1.4 * len(labels)), 3.4))
    ax.bar(labels, values, color=[COLORS.get(lbl, "#888") for lbl in labels])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    _save(fig, path)


def overlap_heatmap(matrix, ks, path, title):
    fig, ax = plt.subplots(figsize=(1 + 0.7 * len(ks), 2.4))
    im = ax.imshow(np.asarray(matrix)[None, :], vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(ks)), [str(k) for k in ks])
    ax.set_yticks([])
    for i, v in enumerate(matrix):
        ax.text(i, 0, f"{v:.2f}", ha="center", va="center", color="white" if v < 0.6 else "black", fontsize=8)
    ax.set_xlabel("K")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.03)
    _save(fig, path)
