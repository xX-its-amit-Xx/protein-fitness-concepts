"""protein_fitness_concepts.

Concept-enriched interpretability for protein language model (PLM)-based
fitness prediction.

The pipeline is:

    sequences --(embed.py)--> per-residue ESM-2 embeddings
              --(sae.py / train_sae.py)--> sparse, overcomplete feature codes
              --(concepts.py)--> features aligned to known biology (AUROC)
              --(attribute.py)--> per-residue / per-concept attributions
              --(benchmark.py)--> ProteinGym Spearman + concept-alignment Jaccard

Heavy / network-bound dependencies (`esm`, `transformers`, `captum`, `shap`,
`Bio`) are imported lazily inside the modules that need them, so importing this
package and running the SAE / metric code never requires a model download.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .sae import SAEConfig, SparseAutoencoder, resample_dead_features

__all__ = [
    "SparseAutoencoder",
    "SAEConfig",
    "resample_dead_features",
    "__version__",
]
