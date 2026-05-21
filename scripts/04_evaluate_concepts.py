#!/usr/bin/env python
"""Score a trained SAE's features against per-residue biological concepts and
write the concept-alignment report + figures.

Builds annotations from a precomputed ``.npz`` (keys ``matrix`` (N, C),
``names``) when given, otherwise falls back to synthetic annotations so the
script always produces a number. Emits a JSON report and, with ``--figures``,
the AUROC heatmap and per-concept best-feature bar plot.

Example
-------
    python scripts/04_evaluate_concepts.py \
        --sae artifacts/sae.pt --embeddings data/embeddings.npz \
        --annotations data/annotations.npz --figures artifacts/figs
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402

from protein_fitness_concepts.concepts import (  # noqa: E402
    ConceptAnnotations,
    align_features_to_concepts,
    build_synthetic_annotations,
    compute_activations,
    feature_concept_auroc,
)
from protein_fitness_concepts.train_sae import load_sae  # noqa: E402


def _load_embeddings(path: str) -> np.ndarray:
    arr = np.load(path, allow_pickle=True)
    if hasattr(arr, "files") and "embeddings" in arr.files:
        return np.asarray(arr["embeddings"], dtype=np.float32)
    return np.asarray(arr, dtype=np.float32)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate SAE features against concepts.")
    p.add_argument("--sae", required=True)
    p.add_argument("--embeddings", required=True)
    p.add_argument("--annotations", default=None)
    p.add_argument("--out", default="artifacts/concept_alignment.json")
    p.add_argument("--figures", default=None, help="directory to write figures into")
    p.add_argument("--device", default="cpu")
    p.add_argument("--min-active-fraction", type=float, default=1e-4)
    args = p.parse_args()

    sae, _ = load_sae(args.sae, map_location=args.device)
    emb = _load_embeddings(args.embeddings)
    acts = compute_activations(sae, emb, device=args.device)

    if args.annotations:
        npz = np.load(args.annotations, allow_pickle=True)
        ann = ConceptAnnotations(names=list(npz["names"]), matrix=npz["matrix"])
    else:
        print("[04] No --annotations given; using synthetic annotations.")
        ann = build_synthetic_annotations(acts.shape[0])

    auroc = feature_concept_auroc(acts, ann)
    report = align_features_to_concepts(
        auroc, ann.names, activations=acts, min_active_fraction=args.min_active_fraction
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)

    print(f"[04] mean max-AUROC = {report['mean_max_auroc']:.4f} "
          f"over {report['n_scored_features']} features")
    for name, info in report["per_concept_best_feature"].items():
        au = info["auroc"]
        print(f"      {name:>16}: best feature {info['feature']} AUROC={au:.3f}"
              if au is not None else f"      {name:>16}: (no signal)")
    print(f"[04] wrote {args.out}")

    if args.figures:
        from protein_fitness_concepts.viz import alignment_bar_plot, concept_confusion_plot

        figdir = Path(args.figures)
        concept_confusion_plot(auroc, ann.names, save_path=figdir / "concept_confusion.png")
        alignment_bar_plot(report["per_concept_best_feature"],
                           save_path=figdir / "concept_alignment_bars.png")
        print(f"[04] wrote figures -> {figdir}/")


if __name__ == "__main__":
    main()
