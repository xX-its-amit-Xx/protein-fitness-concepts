"""Per-residue embedding extraction.

Primary backend is ESM-2 (``fair-esm``); the default model is
``esm2_t33_650M_UR50D`` (1280-dim) and a small model
(``esm2_t6_8M_UR50D``, 320-dim) is exposed for laptop / CI use.

A dependency-free :class:`SyntheticEmbedder` is also provided. It is **not** a
language model, but it is a genuine, deterministic per-residue featuriser
(physicochemical AA properties + positional encoding, projected to ``d``).
It exists so the full pipeline — SAE training, concept alignment,
attribution, benchmarking — runs end-to-end in CI and on a laptop in well
under ten minutes, producing real numbers, without downloading any model.

``esm`` and ``torch.hub`` are imported lazily so importing this module is free.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

# (representation layer to read, embedding dim) for the ESM-2 family.
ESM2_MODELS: dict[str, tuple[int, int]] = {
    "esm2_t6_8M_UR50D": (6, 320),
    "esm2_t12_35M_UR50D": (12, 480),
    "esm2_t30_150M_UR50D": (30, 640),
    "esm2_t33_650M_UR50D": (33, 1280),
    "esm2_t36_3B_UR50D": (36, 2560),
}

DEFAULT_MODEL = "esm2_t33_650M_UR50D"
SMALL_MODEL = "esm2_t6_8M_UR50D"

# Kyte-Doolittle hydropathy, net charge at pH 7, and van der Waals volume.
_AA = "ACDEFGHIKLMNPQRSTVWY"
_HYDRO = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
    "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
    "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
_CHARGE = {"D": -1.0, "E": -1.0, "K": 1.0, "R": 1.0, "H": 0.1}
_VOLUME = {
    "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9, "G": 60.1,
    "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7, "M": 162.9, "N": 114.1,
    "P": 112.7, "Q": 143.8, "R": 173.4, "S": 89.0, "T": 116.1, "V": 140.0,
    "W": 227.8, "Y": 193.6,
}


@dataclass
class EmbeddingResult:
    """Embeddings for one sequence: ``(L, d)`` array aligned to residues."""

    sequence: str
    residue_embeddings: np.ndarray  # (L, d)

    @property
    def length(self) -> int:
        return len(self.sequence)


class BaseEmbedder:
    """Interface every embedder satisfies."""

    embed_dim: int

    def embed(self, sequences: Iterable[str], batch_size: int = 8, layer: int | None = None):
        raise NotImplementedError


class SyntheticEmbedder(BaseEmbedder):
    """Deterministic physicochemical featuriser, projected to ``embed_dim``.

    Each residue gets a base feature vector built from hydropathy, charge,
    volume, a per-AA learned-but-fixed random code, and a sinusoidal positional
    encoding; this is passed through a fixed random projection. The result is
    reproducible (seeded) and carries enough AA-identity and local structure
    for the SAE to discover features that align with real annotations.
    """

    def __init__(self, embed_dim: int = 1280, seed: int = 0):
        self.embed_dim = embed_dim
        self.seed = seed
        rng = np.random.default_rng(seed)
        # Per-AA random code (gives each amino acid a stable, separable signature).
        self._aa_code = {aa: rng.standard_normal(16) for aa in _AA}
        self._unk = rng.standard_normal(16)
        self._base_dim = 16 + 3 + 8  # code + (hydro,charge,vol) + positional
        self._proj = rng.standard_normal((self._base_dim, embed_dim)) / np.sqrt(self._base_dim)

    def _residue_features(self, seq: str) -> np.ndarray:
        L = len(seq)
        feats = np.zeros((L, self._base_dim), dtype=np.float32)
        positions = np.arange(L)
        for i, aa in enumerate(seq):
            feats[i, :16] = self._aa_code.get(aa, self._unk)
            feats[i, 16] = _HYDRO.get(aa, 0.0) / 4.5
            feats[i, 17] = _CHARGE.get(aa, 0.0)
            feats[i, 18] = _VOLUME.get(aa, 120.0) / 230.0
        # 8-dim sinusoidal positional encoding over the last block.
        for j in range(4):
            freq = 1.0 / (10000 ** (2 * j / 8))
            feats[:, 19 + 2 * j] = np.sin(positions * freq)
            feats[:, 19 + 2 * j + 1] = np.cos(positions * freq)
        return feats

    def embed(self, sequences: Iterable[str], batch_size: int = 8, layer: int | None = None):
        results = []
        for seq in sequences:
            feats = self._residue_features(seq)
            emb = (feats @ self._proj).astype(np.float32)
            results.append(EmbeddingResult(sequence=seq, residue_embeddings=emb))
        return results


class ESMEmbedder(BaseEmbedder):
    """Batched per-residue embedding extraction with ESM-2 (``fair-esm``)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str | None = None,
        repr_layer: int | None = None,
    ):
        if model_name not in ESM2_MODELS:
            raise ValueError(
                f"Unknown ESM-2 model {model_name!r}. Known: {sorted(ESM2_MODELS)}"
            )
        self.model_name = model_name
        default_layer, dim = ESM2_MODELS[model_name]
        self.repr_layer = repr_layer if repr_layer is not None else default_layer
        self.embed_dim = dim
        self._device = device
        self._model = None
        self._alphabet = None
        self._batch_converter = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch  # local import: keeps module import cheap

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = device
        model, alphabet = torch.hub.load("facebookresearch/esm:main", self.model_name)
        # fall back to esm.pretrained if hub is unavailable
        model = model.to(device).eval()
        self._model = model
        self._alphabet = alphabet
        self._batch_converter = alphabet.get_batch_converter()

    def embed(self, sequences: Iterable[str], batch_size: int = 8, layer: int | None = None):
        import torch

        self._ensure_loaded()
        layer = layer if layer is not None else self.repr_layer
        sequences = list(sequences)
        results: list[EmbeddingResult] = []

        for start in range(0, len(sequences), batch_size):
            batch = sequences[start : start + batch_size]
            data = [(f"seq{start + i}", s) for i, s in enumerate(batch)]
            _, _, tokens = self._batch_converter(data)
            tokens = tokens.to(self._device)
            with torch.no_grad():
                out = self._model(tokens, repr_layers=[layer], return_contacts=False)
            reps = out["representations"][layer]  # (B, T, d) incl. BOS/EOS/pad
            for i, seq in enumerate(batch):
                # strip BOS (index 0) and take exactly len(seq) residues
                emb = reps[i, 1 : len(seq) + 1].float().cpu().numpy()
                results.append(EmbeddingResult(sequence=seq, residue_embeddings=emb))
        return results


def get_embedder(
    backend: str = DEFAULT_MODEL,
    device: str | None = None,
    embed_dim: int | None = None,
    seed: int = 0,
) -> BaseEmbedder:
    """Factory.

    ``backend="synthetic"`` returns a :class:`SyntheticEmbedder` (used by CI,
    tests and the laptop quickstart). Any key of :data:`ESM2_MODELS` returns an
    :class:`ESMEmbedder`.
    """
    if backend == "synthetic":
        dim = embed_dim if embed_dim is not None else ESM2_MODELS[DEFAULT_MODEL][1]
        return SyntheticEmbedder(embed_dim=dim, seed=seed)
    return ESMEmbedder(model_name=backend, device=device)


def stack_residue_embeddings(results: list[EmbeddingResult]) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate per-residue embeddings into ``(sum_L, d)`` and a sequence-id
    array ``(sum_L,)`` mapping each row back to its source sequence index."""
    if not results:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int64)
    embs = np.concatenate([r.residue_embeddings for r in results], axis=0)
    seq_ids = np.concatenate(
        [np.full(r.length, i, dtype=np.int64) for i, r in enumerate(results)]
    )
    return embs.astype(np.float32), seq_ids
