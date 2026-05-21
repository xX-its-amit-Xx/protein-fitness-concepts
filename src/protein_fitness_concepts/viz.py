"""Visualisation helpers: concept-activation UMAP, residue-attribution logos,
and concept-vs-annotation confusion plots.

All functions return a Matplotlib ``Figure`` and optionally save it. ``umap``
is imported lazily so importing this module stays cheap.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # headless-safe; notebooks can override with %matplotlib inline
import matplotlib.pyplot as plt  # noqa: E402


def _maybe_save(fig, save_path: str | Path | None) -> None:
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")


def umap_concept_activations(
    activations: np.ndarray,
    labels: np.ndarray | None = None,
    label_name: str = "concept",
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    max_points: int = 5000,
    seed: int = 0,
    save_path: str | Path | None = None,
):
    """2-D UMAP of per-residue SAE activations, coloured by an annotation."""
    import umap  # lazy

    acts = np.asarray(activations, dtype=np.float32)
    if acts.shape[0] > max_points:
        rng = np.random.default_rng(seed)
        sel = rng.choice(acts.shape[0], size=max_points, replace=False)
        acts = acts[sel]
        labels = None if labels is None else np.asarray(labels)[sel]

    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed)
    emb = reducer.fit_transform(acts)

    fig, ax = plt.subplots(figsize=(6, 5))
    if labels is None:
        ax.scatter(emb[:, 0], emb[:, 1], s=4, alpha=0.6)
    else:
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels, s=4, alpha=0.7, cmap="coolwarm")
        fig.colorbar(sc, ax=ax, label=label_name)
    ax.set_title("UMAP of SAE concept activations")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    _maybe_save(fig, save_path)
    return fig


def residue_attribution_plot(
    sequence: str,
    saliency: np.ndarray,
    functional_positions: Sequence[int] | None = None,
    title: str = "Per-residue attribution",
    window: tuple[int, int] | None = None,
    save_path: str | Path | None = None,
):
    """Sequence-logo-style bar plot of per-residue attribution.

    Bars are coloured by sign; if ``functional_positions`` is given those
    residues are outlined so over/under-attribution is visible at a glance.
    """
    sal = np.asarray(saliency, dtype=np.float64)
    n = len(sal)
    start, end = window or (0, n)
    start, end = max(0, start), min(n, end)
    xs = np.arange(start, end)
    vals = sal[start:end]

    fig, ax = plt.subplots(figsize=(max(6, (end - start) * 0.18), 3))
    colors = ["#c0392b" if v >= 0 else "#2c3e50" for v in vals]
    ax.bar(xs, vals, color=colors, width=0.9)
    func = set(int(p) for p in (functional_positions or []))
    for p in func:
        if start <= p < end:
            ax.axvspan(p - 0.5, p + 0.5, color="#27ae60", alpha=0.25, zorder=0)
    if (end - start) <= 80 and sequence:
        ax.set_xticks(xs)
        ax.set_xticklabels(list(sequence[start:end]), fontsize=6)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(title)
    ax.set_ylabel("attribution")
    ax.set_xlabel("residue")
    _maybe_save(fig, save_path)
    return fig


def concept_confusion_plot(
    auroc_matrix: np.ndarray,
    concept_names: Sequence[str],
    top_features: int = 40,
    save_path: str | Path | None = None,
):
    """Heatmap of folded feature-vs-concept AUROC for the most concept-aligned
    features (rows = features, columns = concepts)."""
    folded = np.where(np.isnan(auroc_matrix), 0.5, np.maximum(auroc_matrix, 1 - auroc_matrix))
    best = folded.max(axis=1)
    order = np.argsort(-best)[:top_features]
    sub = folded[order]

    fig, ax = plt.subplots(figsize=(max(4, len(concept_names) * 0.8), max(4, top_features * 0.18)))
    im = ax.imshow(sub, aspect="auto", cmap="viridis", vmin=0.5, vmax=1.0)
    ax.set_xticks(range(len(concept_names)))
    ax.set_xticklabels(concept_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"f{int(i)}" for i in order], fontsize=6)
    ax.set_title("Feature → concept alignment (folded AUROC)")
    fig.colorbar(im, ax=ax, label="max(AUROC, 1-AUROC)")
    _maybe_save(fig, save_path)
    return fig


def alignment_bar_plot(
    per_concept_best_feature: dict,
    save_path: str | Path | None = None,
):
    """Bar plot of the best achievable AUROC per concept."""
    names = list(per_concept_best_feature.keys())
    vals = [per_concept_best_feature[n]["auroc"] or 0.0 for n in names]
    fig, ax = plt.subplots(figsize=(max(4, len(names) * 0.8), 3.5))
    ax.bar(names, vals, color="#2980b9")
    ax.axhline(0.5, color="gray", ls="--", lw=0.8, label="chance")
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("best feature AUROC")
    ax.set_title("Most concept-aligned feature per annotation")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    _maybe_save(fig, save_path)
    return fig
