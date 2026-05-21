#!/usr/bin/env python
"""Extract per-residue PLM embeddings for a set of sequences.

Reads sequences from a FASTA file (or a ProteinGym assay CSV's wild types /
mutated sequences) and writes a single ``(sum_L, d)`` embedding matrix plus a
``seq_ids`` array mapping each row back to its source sequence.

Examples
--------
    # ESM-2 650M on a FASTA (needs a GPU for the big model)
    python scripts/02_extract_embeddings.py \
        --fasta data/wildtypes.fasta --backend esm2_t33_650M_UR50D \
        --out data/embeddings.npz

    # Laptop / CI: small model or the dependency-free synthetic backend
    python scripts/02_extract_embeddings.py \
        --fasta data/wildtypes.fasta --backend synthetic --out data/embeddings.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protein_fitness_concepts.embed import get_embedder, stack_residue_embeddings  # noqa: E402


def read_fasta(path: str) -> tuple[list[str], list[str]]:
    names, seqs, cur = [], [], []
    name = None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    seqs.append("".join(cur))
                name = line[1:].split()[0]
                names.append(name)
                cur = []
            else:
                cur.append(line)
    if name is not None:
        seqs.append("".join(cur))
    return names, seqs


def main() -> None:
    p = argparse.ArgumentParser(description="Extract per-residue PLM embeddings.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--fasta", type=str, help="FASTA of sequences to embed")
    src.add_argument("--csv", type=str, help="ProteinGym assay CSV (uses mutated_sequence column)")
    p.add_argument("--backend", default="esm2_t33_650M_UR50D",
                   help="ESM-2 model name or 'synthetic'")
    p.add_argument("--out", default="data/embeddings.npz")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default=None)
    p.add_argument("--embed-dim", type=int, default=1280, help="only used by synthetic backend")
    p.add_argument("--max-seqs", type=int, default=None)
    args = p.parse_args()

    if args.fasta:
        names, seqs = read_fasta(args.fasta)
    else:
        import pandas as pd

        df = pd.read_csv(args.csv)
        col = "mutated_sequence" if "mutated_sequence" in df.columns else df.columns[0]
        seqs = df[col].astype(str).tolist()
        names = [f"seq{i}" for i in range(len(seqs))]

    if args.max_seqs:
        names, seqs = names[: args.max_seqs], seqs[: args.max_seqs]

    print(f"[02] Embedding {len(seqs)} sequences with backend={args.backend}")
    embedder = get_embedder(args.backend, device=args.device, embed_dim=args.embed_dim)
    results = embedder.embed(seqs, batch_size=args.batch_size)
    embeddings, seq_ids = stack_residue_embeddings(results)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        embeddings=embeddings,
        seq_ids=seq_ids,
        names=np.array(names, dtype=object),
        lengths=np.array([r.length for r in results]),
    )
    print(f"[02] Wrote {embeddings.shape} embeddings -> {args.out} (dim={embedder.embed_dim})")


if __name__ == "__main__":
    main()
