"""Map SAE features to human-interpretable biological concepts.

Given the sparse feature activations of trained SAE on per-residue PLM
embeddings, and a set of per-residue binary annotations (active site, binding
site, secondary structure, conservation, ...), we ask: *how well does each
latent feature line up with known biology?*

Concept-alignment metric (as specified)
---------------------------------------
For every SAE feature we treat its activation as a per-residue score and, for
each candidate annotation, compute the AUROC of using that score to predict the
annotation. The feature's "concept" is the annotation with the **maximum
AUROC**, and the headline metric is the **mean max-AUROC across features**.
A feature that fires on, say, beta-sheet residues will score a high max-AUROC
against the "sheet" annotation; an uninterpretable feature will sit near 0.5.

The AUROC is computed in a vectorised, tie-aware way (Mann-Whitney U via rank
sums) so all features are scored at once against each annotation. No model
download is needed; this module operates on numpy arrays.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Annotation container
# ---------------------------------------------------------------------------


@dataclass
class ConceptAnnotations:
    """Per-residue binary annotations aligned row-for-row with activations.

    ``matrix`` has shape ``(n_residues, n_concepts)`` with values in ``{0, 1}``
    or ``np.nan`` where an annotation is unknown for that residue (those
    residues are excluded from that concept's AUROC).
    """

    names: list[str]
    matrix: np.ndarray  # (n_residues, n_concepts)

    def __post_init__(self) -> None:
        self.matrix = np.asarray(self.matrix, dtype=np.float32)
        if self.matrix.ndim != 2:
            raise ValueError("annotation matrix must be 2D (n_residues, n_concepts)")
        if self.matrix.shape[1] != len(self.names):
            raise ValueError("len(names) must equal matrix.shape[1]")

    @property
    def n_residues(self) -> int:
        return self.matrix.shape[0]

    @property
    def n_concepts(self) -> int:
        return len(self.names)


# ---------------------------------------------------------------------------
# Vectorised AUROC
# ---------------------------------------------------------------------------


def _rankdata_axis0(a: np.ndarray) -> np.ndarray:
    """Average ranks down each column (tie-aware), like scipy.stats.rankdata."""
    try:
        from scipy.stats import rankdata

        return rankdata(a, axis=0)
    except Exception:  # pragma: no cover - scipy always present, but be safe
        order = a.argsort(axis=0)
        ranks = np.empty_like(order, dtype=np.float64)
        n = a.shape[0]
        arange = np.arange(1, n + 1)
        for j in range(a.shape[1]):
            ranks[order[:, j], j] = arange
        return ranks


def auroc_vectorised(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """AUROC of each column of ``scores`` against binary ``labels``.

    Parameters
    ----------
    scores: ``(n_samples, n_features)`` real-valued.
    labels: ``(n_samples,)`` in ``{0, 1}`` with possible ``np.nan`` to ignore.

    Returns an array ``(n_features,)``; entries are ``np.nan`` when the label
    has no positives or no negatives.
    """
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if scores.ndim == 1:
        scores = scores[:, None]

    valid = ~np.isnan(labels)
    scores = scores[valid]
    labels = labels[valid]
    n = labels.shape[0]
    n_pos = float((labels == 1).sum())
    n_neg = float((labels == 0).sum())
    if n_pos == 0 or n_neg == 0 or n == 0:
        return np.full(scores.shape[1], np.nan)

    ranks = _rankdata_axis0(scores)  # (n_samples, n_features)
    pos_mask = labels == 1
    sum_ranks_pos = ranks[pos_mask].sum(axis=0)
    auroc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return auroc


def feature_concept_auroc(
    activations: np.ndarray, annotations: ConceptAnnotations
) -> np.ndarray:
    """Return AUROC matrix of shape ``(n_features, n_concepts)``."""
    n_feat = activations.shape[1]
    mat = np.full((n_feat, annotations.n_concepts), np.nan, dtype=np.float64)
    for c in range(annotations.n_concepts):
        mat[:, c] = auroc_vectorised(activations, annotations.matrix[:, c])
    return mat


# ---------------------------------------------------------------------------
# Alignment summaries
# ---------------------------------------------------------------------------


def _fold_directionality(auroc_matrix: np.ndarray) -> np.ndarray:
    """A feature can predict a concept by being high *or* low; fold AUROC about
    0.5 so ``max(auroc, 1-auroc)`` measures discriminative power either way."""
    return np.where(np.isnan(auroc_matrix), np.nan, np.maximum(auroc_matrix, 1.0 - auroc_matrix))


def align_features_to_concepts(
    auroc_matrix: np.ndarray,
    concept_names: Sequence[str],
    activations: np.ndarray | None = None,
    min_active_fraction: float = 0.0,
    fold: bool = True,
) -> dict:
    """Assign each feature to its best concept and summarise alignment.

    Returns a dict with:
      - ``mean_max_auroc``: headline metric (mean over scored features).
      - ``per_feature``: list of ``{feature, best_concept, max_auroc}``.
      - ``per_concept_best_feature``: best feature index per concept.
    Features that never activate (if ``activations`` given and below
    ``min_active_fraction``) are excluded from the mean.
    """
    folded = _fold_directionality(auroc_matrix) if fold else auroc_matrix
    n_feat, _ = folded.shape

    keep = np.ones(n_feat, dtype=bool)
    if activations is not None and min_active_fraction > 0:
        active_frac = (activations > 0).mean(axis=0)
        keep = active_frac >= min_active_fraction

    # rows that are entirely NaN can't be scored
    row_has_value = ~np.all(np.isnan(folded), axis=1)
    keep = keep & row_has_value

    best_idx = np.full(n_feat, -1, dtype=int)
    best_val = np.full(n_feat, np.nan, dtype=float)
    valid_rows = np.where(row_has_value)[0]
    if valid_rows.size:
        sub = np.nan_to_num(folded[valid_rows], nan=-np.inf)
        bi = sub.argmax(axis=1)
        best_idx[valid_rows] = bi
        best_val[valid_rows] = folded[valid_rows, bi]

    scored = best_val[keep]
    mean_max = float(np.nanmean(scored)) if scored.size else float("nan")

    per_feature = [
        {
            "feature": int(i),
            "best_concept": concept_names[best_idx[i]] if best_idx[i] >= 0 else None,
            "max_auroc": float(best_val[i]) if not np.isnan(best_val[i]) else None,
            "scored": bool(keep[i]),
        }
        for i in range(n_feat)
    ]

    per_concept_best = {}
    for c, name in enumerate(concept_names):
        col = folded[:, c]
        if np.all(np.isnan(col)):
            per_concept_best[name] = {"feature": None, "auroc": None}
            continue
        f = int(np.nanargmax(col))
        per_concept_best[name] = {"feature": f, "auroc": float(col[f])}

    return {
        "mean_max_auroc": mean_max,
        "n_scored_features": int(keep.sum()),
        "per_feature": per_feature,
        "per_concept_best_feature": per_concept_best,
    }


def compute_activations(sae, embeddings: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Run embeddings through a trained SAE, applying its stored input
    normalisation, and return post-activation feature codes ``(N, d_hidden)``."""
    import torch

    x = np.asarray(embeddings, dtype=np.float32)
    if x.shape[1] != sae.config.d_in:
        raise ValueError(
            f"Embedding dim {x.shape[1]} != SAE d_in {sae.config.d_in}. "
            "The SAE must be trained on embeddings from the same backend/model."
        )
    if hasattr(sae, "input_mean") and hasattr(sae, "input_scale"):
        mean = sae.input_mean.detach().cpu().numpy()
        scale = float(sae.input_scale.detach().cpu().numpy())
        x = (x - mean) * scale
    sae = sae.to(device).eval()
    with torch.no_grad():
        acts = sae.encode(torch.as_tensor(x, device=device))[1]
    return acts.cpu().numpy()


# ---------------------------------------------------------------------------
# Building annotations from real biological sources (optional, lazy deps)
# ---------------------------------------------------------------------------


def conservation_from_msa(
    alignment_path: str | Path,
    query_index: int = 0,
    threshold: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-residue conservation for the query sequence in a (jackhmmer/HMMER)
    MSA, projected onto the query's ungapped columns.

    Returns ``(conservation, binary)`` where ``conservation`` is the column
    identity fraction (most-common residue frequency) and ``binary`` is
    ``conservation >= threshold``. Reads FASTA/Stockholm via Biopython.
    """
    from Bio import AlignIO  # lazy

    fmt = "stockholm" if str(alignment_path).endswith((".sto", ".stockholm")) else "fasta"
    aln = AlignIO.read(str(alignment_path), fmt)
    arr = np.array([list(str(rec.seq)) for rec in aln])
    query = arr[query_index]
    cons = []
    for col in range(arr.shape[1]):
        if query[col] == "-":
            continue
        column = arr[:, col]
        column = column[column != "-"]
        if column.size == 0:
            cons.append(0.0)
            continue
        _, counts = np.unique(column, return_counts=True)
        cons.append(counts.max() / column.size)
    cons = np.asarray(cons, dtype=np.float32)
    return cons, (cons >= threshold).astype(np.float32)


def annotations_from_uniprot_features(
    accession: str,
    seq_len: int,
    feature_types: Sequence[str] = ("Active site", "Binding site", "Site"),
    timeout: int = 30,
) -> ConceptAnnotations:
    """Build per-residue binary annotations from the UniProt REST API.

    Downloads ``https://rest.uniprot.org/uniprotkb/{accession}.json`` and turns
    each requested feature type into a 0/1 vector over ``seq_len`` residues.
    """
    import requests  # lazy

    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    cols = {ft: np.zeros(seq_len, dtype=np.float32) for ft in feature_types}
    for feat in data.get("features", []):
        ftype = feat.get("type")
        if ftype not in cols:
            continue
        loc = feat.get("location", {})
        start = loc.get("start", {}).get("value")
        end = loc.get("end", {}).get("value")
        if start is None or end is None:
            continue
        # UniProt is 1-based, inclusive
        cols[ftype][max(0, start - 1) : min(seq_len, end)] = 1.0
    return ConceptAnnotations(names=list(cols.keys()), matrix=np.stack(list(cols.values()), axis=1))


def build_synthetic_annotations(
    n_residues: int,
    seed: int = 0,
    concepts: Sequence[str] = ("active_site", "binding_site", "helix", "sheet", "conserved"),
) -> ConceptAnnotations:
    """Generate plausible sparse per-residue annotations for smoke tests."""
    rng = np.random.default_rng(seed)
    cols = []
    for i, _ in enumerate(concepts):
        prevalence = [0.03, 0.08, 0.35, 0.25, 0.20][i % 5]
        cols.append((rng.random(n_residues) < prevalence).astype(np.float32))
    return ConceptAnnotations(names=list(concepts), matrix=np.stack(cols, axis=1))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Score SAE features against per-residue concepts.")
    p.add_argument("--sae", type=str, required=True, help="path to trained SAE checkpoint (.pt)")
    p.add_argument("--embeddings", type=str, required=True, help=".npy of (N, d) residue embeddings")
    p.add_argument("--annotations", type=str, default=None,
                   help=".npz with arrays 'matrix' (N, C) and 'names'; synthetic if omitted")
    p.add_argument("--out", type=str, default="artifacts/concept_alignment.json")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--min-active-fraction", type=float, default=1e-4)
    args = p.parse_args(argv)

    from .train_sae import load_sae

    sae, _ = load_sae(args.sae, map_location=args.device)
    emb = np.load(args.embeddings)
    emb = emb["embeddings"] if hasattr(emb, "files") and "embeddings" in emb.files else emb
    acts = compute_activations(sae, np.asarray(emb), device=args.device)

    if args.annotations:
        npz = np.load(args.annotations, allow_pickle=True)
        ann = ConceptAnnotations(names=list(npz["names"]), matrix=npz["matrix"])
    else:
        ann = build_synthetic_annotations(acts.shape[0])

    auroc = feature_concept_auroc(acts, ann)
    result = align_features_to_concepts(
        auroc, ann.names, activations=acts, min_active_fraction=args.min_active_fraction
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[concepts] mean max-AUROC = {result['mean_max_auroc']:.4f} "
          f"over {result['n_scored_features']} features")
    print(f"[concepts] wrote {args.out}")


if __name__ == "__main__":
    main()
