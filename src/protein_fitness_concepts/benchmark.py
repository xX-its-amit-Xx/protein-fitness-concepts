"""ProteinGym deep-mutational-scanning (DMS) evaluation.

For one assay we:

1. Embed every mutated sequence (per-residue, then mean-pool).
2. Train a fitness head on a held-out split and report **Spearman** between
   predicted and measured DMS scores.
3. Attribute the wild-type prediction back to residues (integrated gradients)
   and compute the **concept-attribution alignment metric**: the Jaccard
   overlap between the top-k attributed residues and the ground-truth
   functional residues (from UniProt/InterPro annotations).

A synthetic assay generator (:func:`make_synthetic_assay`) lets the whole thing
run — and produce real Spearman/Jaccard numbers — with no ProteinGym download
and no model, which is what the smoke test and CI exercise.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_MUT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")
_AA = "ACDEFGHIKLMNPQRSTVWY"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class DMSAssay:
    name: str
    wt_sequence: str
    mutants: list[str]                 # e.g. ["A123V", "G45D:K67R", ...]
    mutated_sequences: list[str]
    scores: np.ndarray                 # (N,) DMS fitness scores
    functional_positions: set[int] = field(default_factory=set)  # 0-based

    def __post_init__(self) -> None:
        self.scores = np.asarray(self.scores, dtype=np.float32)


def parse_mutations(mutant: str) -> list[tuple[str, int, str]]:
    """Parse a ProteinGym mutant string ("A123V" or "A12V:G34D") to a list of
    ``(wt_aa, position_0based, mut_aa)``."""
    out = []
    for token in str(mutant).split(":"):
        m = _MUT_RE.match(token.strip())
        if m:
            wt, pos, mut = m.group(1), int(m.group(2)) - 1, m.group(3)
            out.append((wt, pos, mut))
    return out


def apply_mutations(wt: str, mutant: str) -> str:
    seq = list(wt)
    for _, pos, mut in parse_mutations(mutant):
        if 0 <= pos < len(seq):
            seq[pos] = mut
    return "".join(seq)


def load_proteingym_assay(
    csv_path: str | Path,
    wt_sequence: str | None = None,
    functional_positions: set[int] | None = None,
) -> DMSAssay:
    """Load a ProteinGym substitution assay CSV.

    Expects columns ``mutant``/``mutant`` and ``DMS_score`` and either a
    ``mutated_sequence`` column or a provided ``wt_sequence`` to reconstruct
    sequences from the mutant strings.
    """
    import pandas as pd

    df = pd.read_csv(csv_path)
    mut_col = "mutant" if "mutant" in df.columns else "mutated"
    score_col = "DMS_score" if "DMS_score" in df.columns else df.columns[-1]
    mutants = df[mut_col].astype(str).tolist()

    if "mutated_sequence" in df.columns:
        seqs = df["mutated_sequence"].astype(str).tolist()
        if wt_sequence is None:
            # infer WT by reverting the first single mutant
            first = parse_mutations(mutants[0])
            if first and len(first) == 1:
                wt, pos, _ = first[0]
                s = list(seqs[0])
                s[pos] = wt
                wt_sequence = "".join(s)
            else:
                wt_sequence = seqs[0]
    else:
        if wt_sequence is None:
            raise ValueError("Need wt_sequence when 'mutated_sequence' column is absent.")
        seqs = [apply_mutations(wt_sequence, m) for m in mutants]

    return DMSAssay(
        name=Path(csv_path).stem,
        wt_sequence=wt_sequence,
        mutants=mutants,
        mutated_sequences=seqs,
        scores=df[score_col].to_numpy(dtype=np.float32),
        functional_positions=set(functional_positions or set()),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def spearman(pred: np.ndarray, true: np.ndarray) -> float:
    from scipy.stats import spearmanr

    if len(pred) < 3:
        return float("nan")
    rho, _ = spearmanr(pred, true)
    return float(rho)


def topk_jaccard(saliency: np.ndarray, functional_positions: set[int], k: int | None = None) -> float:
    """Jaccard overlap of the top-``k`` |saliency| residues with the ground-truth
    functional residue set. ``k`` defaults to the number of functional residues."""
    functional = set(int(p) for p in functional_positions if 0 <= int(p) < len(saliency))
    if not functional:
        return float("nan")
    k = k or len(functional)
    k = min(k, len(saliency))
    top = set(np.argsort(-np.abs(saliency))[:k].tolist())
    inter = len(top & functional)
    union = len(top | functional)
    return inter / union if union else float("nan")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass
class AssayResult:
    name: str
    n_variants: int
    spearman: float
    jaccard_topk: float
    k: int
    n_functional: int


def evaluate_assay(
    assay: DMSAssay,
    embedder,
    sae=None,
    head_hidden: int = 0,
    test_frac: float = 0.3,
    top_k: int | None = None,
    batch_size: int = 16,
    ig_steps: int = 32,
    device: str = "cpu",
    seed: int = 0,
) -> AssayResult:
    from .attribute import attribute_sequence, train_fitness_head

    rng = np.random.default_rng(seed)
    n = len(assay.mutated_sequences)

    # 1. embed + mean-pool each mutated sequence
    results = embedder.embed(assay.mutated_sequences, batch_size=batch_size)
    X = np.stack([r.residue_embeddings.mean(axis=0) for r in results]).astype(np.float32)
    y = assay.scores
    d = X.shape[1]

    # 2. held-out split + Spearman
    idx = rng.permutation(n)
    n_test = max(1, int(round(test_frac * n)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    head = train_fitness_head(
        X[train_idx], y[train_idx], d_in=d, hidden=head_hidden, device=device, seed=seed
    )
    import torch

    with torch.no_grad():
        pred = head(torch.as_tensor(X[test_idx], device=device).unsqueeze(1)).cpu().numpy()
    rho = spearman(pred, y[test_idx])

    # 3. attribute the wild-type and measure functional-residue alignment
    wt_emb = embedder.embed([assay.wt_sequence])[0].residue_embeddings
    attr = attribute_sequence(head, wt_emb, sae=sae, steps=ig_steps, device=device)
    sal = attr["residue_saliency"]
    k = top_k or (len(assay.functional_positions) or 10)
    jac = topk_jaccard(sal, assay.functional_positions, k=k)

    return AssayResult(
        name=assay.name,
        n_variants=n,
        spearman=rho,
        jaccard_topk=jac,
        k=k,
        n_functional=len(assay.functional_positions),
    )


def evaluate_assays(assays: Sequence[DMSAssay], embedder, **kwargs) -> dict:
    """Evaluate several assays and return per-assay rows + aggregate means."""
    rows = [evaluate_assay(a, embedder, **kwargs) for a in assays]
    valid_rho = [r.spearman for r in rows if not np.isnan(r.spearman)]
    valid_jac = [r.jaccard_topk for r in rows if not np.isnan(r.jaccard_topk)]
    return {
        "assays": [r.__dict__ for r in rows],
        "mean_spearman": float(np.mean(valid_rho)) if valid_rho else float("nan"),
        "mean_jaccard": float(np.mean(valid_jac)) if valid_jac else float("nan"),
        "n_assays": len(rows),
    }


# ---------------------------------------------------------------------------
# Synthetic assay (smoke test / CI; produces real numbers)
# ---------------------------------------------------------------------------


def make_synthetic_assay(
    seq_len: int = 60,
    n_variants: int = 300,
    n_functional: int = 8,
    noise: float = 0.25,
    seed: int = 0,
) -> DMSAssay:
    """A WT sequence with a designated set of functional residues. Each variant
    is a random single substitution; its fitness drops sharply when it hits a
    functional residue (with a residue-specific penalty), so a well-attributed
    predictor's top residues should overlap the functional set — making both
    Spearman and Jaccard meaningful, non-degenerate numbers."""
    rng = np.random.default_rng(seed)
    wt = "".join(rng.choice(list(_AA), size=seq_len))
    functional = set(rng.choice(seq_len, size=n_functional, replace=False).tolist())
    # per-functional-position sensitivity
    sensitivity = {p: rng.uniform(1.0, 3.0) for p in functional}

    mutants, seqs, scores = [], [], []
    for _ in range(n_variants):
        pos = int(rng.integers(seq_len))
        wt_aa = wt[pos]
        choices = [a for a in _AA if a != wt_aa]
        mut_aa = rng.choice(choices)
        mutant = f"{wt_aa}{pos + 1}{mut_aa}"
        seqs.append(apply_mutations(wt, mutant))
        mutants.append(mutant)
        base = rng.normal(0.0, 0.3)
        if pos in functional:
            base -= sensitivity[pos]  # deleterious at functional sites
        scores.append(base + rng.normal(0.0, noise))

    return DMSAssay(
        name=f"synthetic_{seq_len}aa",
        wt_sequence=wt,
        mutants=mutants,
        mutated_sequences=seqs,
        scores=np.asarray(scores, dtype=np.float32),
        functional_positions=functional,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="ProteinGym DMS benchmark with concept-attribution alignment.")
    p.add_argument("--assays", nargs="*", default=None, help="ProteinGym assay CSV paths")
    p.add_argument("--backend", default="synthetic",
                   help="'synthetic' (default) or an ESM-2 model name, e.g. esm2_t6_8M_UR50D")
    p.add_argument("--sae", default=None, help="optional trained SAE checkpoint")
    p.add_argument("--out", default="artifacts/benchmark.json")
    p.add_argument("--n-synthetic", type=int, default=3, help="synthetic assays if --assays absent")
    p.add_argument("--head-hidden", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    from .embed import get_embedder

    embed_dim = None
    if args.backend == "synthetic":
        embed_dim = 320
    embedder = get_embedder(args.backend, device=args.device, embed_dim=embed_dim)

    sae = None
    if args.sae:
        from .train_sae import load_sae

        sae, _ = load_sae(args.sae, map_location=args.device)

    if args.assays:
        assays = [load_proteingym_assay(c) for c in args.assays]
    else:
        assays = [make_synthetic_assay(seed=args.seed + i) for i in range(args.n_synthetic)]

    result = evaluate_assays(assays, embedder, sae=sae, head_hidden=args.head_hidden,
                             device=args.device, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[benchmark] mean Spearman = {result['mean_spearman']:.4f} | "
          f"mean Jaccard = {result['mean_jaccard']:.4f} over {result['n_assays']} assays")
    for row in result["assays"]:
        print(f"  - {row['name']}: rho={row['spearman']:.3f} "
              f"jaccard@{row['k']}={row['jaccard_topk']:.3f} (n={row['n_variants']})")
    print(f"[benchmark] wrote {args.out}")


if __name__ == "__main__":
    main()
