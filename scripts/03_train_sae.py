#!/usr/bin/env python
"""Train a sparse autoencoder on extracted embeddings.

Thin wrapper around ``protein_fitness_concepts.train_sae`` so the numbered
script pipeline is self-contained. Accepts the ``.npz`` produced by
``02_extract_embeddings.py`` (key ``embeddings``) or a plain ``.npy``.

Example
-------
    python scripts/03_train_sae.py \
        --embeddings data/embeddings.npz \
        --d-hidden 4096 --k 32 --steps 4000 --out artifacts/sae.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from protein_fitness_concepts.train_sae import main  # noqa: E402

if __name__ == "__main__":
    main()
