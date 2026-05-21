"""Per-residue attribution for a PLM-embedding fitness predictor.

Two complementary views are produced:

(a) **Integrated gradients** on the raw per-residue embeddings (Sundararajan
    et al. 2017), via Captum when installed and a faithful built-in
    Riemann-sum implementation otherwise. This gives a ``(L, d)`` attribution
    in embedding space, summarised to a ``(L,)`` per-residue saliency.

(b) **Projection onto the SAE concept basis**: the decoder columns of the
    trained SAE are feature directions in embedding space, so we project the
    per-residue attribution onto those directions (weighted by the feature's
    activation) to get a ``(L, n_features)`` concept-attribution map. Folding
    features into their aligned concepts yields a ``(L, n_concepts)`` map — the
    answer to "which *interpretable concepts* drove this fitness prediction at
    each residue".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Downstream fitness predictor
# ---------------------------------------------------------------------------


class FitnessHead(nn.Module):
    """Linear or MLP head on top of per-residue PLM embeddings.

    Input is ``(B, L, d)``; residues are mean-pooled (masking pad positions if
    a mask is given) and mapped to a scalar fitness score ``(B,)``.
    """

    def __init__(self, d_in: int, hidden: int = 0, pool: str = "mean"):
        super().__init__()
        self.pool = pool
        if hidden and hidden > 0:
            self.net = nn.Sequential(
                nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, 1)
            )
        else:
            self.net = nn.Linear(d_in, 1)

    def _pool(self, x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if x.dim() == 2:  # (L, d) single sequence
            x = x.unsqueeze(0)
        if mask is None:
            pooled = x.mean(dim=1)
        else:
            m = mask.unsqueeze(-1).float()
            pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        return pooled

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        pooled = self._pool(x, mask)
        return self.net(pooled).squeeze(-1)


def train_fitness_head(
    X: np.ndarray,
    y: np.ndarray,
    d_in: int,
    hidden: int = 0,
    epochs: int = 200,
    lr: float = 1e-3,
    device: str = "cpu",
    seed: int = 0,
) -> FitnessHead:
    """Train a fitness head from **mean-pooled** sequence embeddings ``X`` (N, d)
    against scalar targets ``y`` (N,). Used by the benchmark; attribution then
    re-runs the trained head on per-residue inputs."""
    torch.manual_seed(seed)
    head = FitnessHead(d_in, hidden=hidden).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    Xt = torch.as_tensor(np.asarray(X, np.float32), device=device)
    yt = torch.as_tensor(np.asarray(y, np.float32), device=device)
    loss_fn = nn.MSELoss()
    head.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        # X is already pooled (N, d); feed as (N, 1, d) so _pool is a no-op mean
        pred = head(Xt.unsqueeze(1))
        loss = loss_fn(pred, yt)
        loss.backward()
        opt.step()
    head.eval()
    return head


# ---------------------------------------------------------------------------
# Integrated gradients
# ---------------------------------------------------------------------------


def integrated_gradients(
    model: nn.Module,
    inp: torch.Tensor,
    baseline: torch.Tensor | None = None,
    steps: int = 50,
    use_captum: bool = True,
) -> torch.Tensor:
    """Integrated gradients of ``model`` output w.r.t. ``inp`` ``(L, d)`` or
    ``(1, L, d)``. Returns attribution with the same residue/embedding shape
    ``(L, d)``."""
    if inp.dim() == 2:
        inp = inp.unsqueeze(0)
    inp = inp.float()
    if baseline is None:
        baseline = torch.zeros_like(inp)

    if use_captum:
        try:
            from captum.attr import IntegratedGradients

            ig = IntegratedGradients(model)
            attr = ig.attribute(inp, baselines=baseline, n_steps=steps)
            return attr.squeeze(0).detach()
        except Exception:
            pass  # fall through to the built-in implementation

    # Built-in Riemann-sum IG (right-Riemann over `steps` points).
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=inp.device)
    total_grad = torch.zeros_like(inp)
    for a in alphas:
        x = (baseline + a * (inp - baseline)).clone().requires_grad_(True)
        out = model(x).sum()
        grad = torch.autograd.grad(out, x)[0]
        total_grad = total_grad + grad
    avg_grad = total_grad / steps
    attr = (inp - baseline) * avg_grad
    return attr.squeeze(0).detach()


def residue_saliency(attr_residue_embed: torch.Tensor | np.ndarray) -> np.ndarray:
    """Collapse a ``(L, d)`` attribution to a ``(L,)`` per-residue saliency
    (sum of attributions over embedding dims)."""
    a = attr_residue_embed
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return np.asarray(a).sum(axis=-1)


# ---------------------------------------------------------------------------
# Projection onto the SAE concept basis
# ---------------------------------------------------------------------------


@dataclass
class ConceptAttribution:
    feature_map: np.ndarray            # (L, n_features)
    concept_map: np.ndarray | None  # (L, n_concepts) or None
    concept_names: list[str] | None


def project_attribution_to_features(
    attr_residue_embed: np.ndarray | torch.Tensor,
    activations: np.ndarray | torch.Tensor,
    sae,
) -> np.ndarray:
    """Project a ``(L, d)`` attribution onto SAE feature directions.

    The decoder columns ``D`` (``d x n_features``) are the feature directions in
    embedding space. The contribution of feature *j* to the attribution at
    residue *r* is ``f_{r,j} * <attr_r, D[:, j]>`` — i.e. how much the active
    feature's direction is aligned with what the predictor cared about.
    Returns ``(L, n_features)``.
    """
    attr = attr_residue_embed.detach().cpu().numpy() if isinstance(attr_residue_embed, torch.Tensor) else np.asarray(attr_residue_embed)
    acts = activations.detach().cpu().numpy() if isinstance(activations, torch.Tensor) else np.asarray(activations)
    D = sae.decoder_weight().detach().cpu().numpy()  # (d, n_features)
    aligned = attr @ D  # (L, n_features): dot of attribution with each direction
    return aligned * acts


def features_to_concepts(
    feature_map: np.ndarray,
    feature_best_concept: Sequence[str | None],
    concept_names: Sequence[str],
) -> np.ndarray:
    """Aggregate a ``(L, n_features)`` map into ``(L, n_concepts)`` by summing
    each feature's contribution into the concept it is aligned with."""
    name_to_idx = {n: i for i, n in enumerate(concept_names)}
    out = np.zeros((feature_map.shape[0], len(concept_names)), dtype=np.float64)
    for j, concept in enumerate(feature_best_concept):
        if concept is None or concept not in name_to_idx:
            continue
        out[:, name_to_idx[concept]] += feature_map[:, j]
    return out


def attribute_sequence(
    head: FitnessHead,
    residue_embeddings: np.ndarray,
    sae=None,
    feature_best_concept: Sequence[str | None] | None = None,
    concept_names: Sequence[str] | None = None,
    steps: int = 50,
    device: str = "cpu",
    use_captum: bool = True,
) -> dict:
    """End-to-end attribution for a single sequence.

    Returns a dict with ``residue_saliency`` ``(L,)``, the raw ``ig`` ``(L, d)``,
    and (if ``sae`` is given) a :class:`ConceptAttribution`.
    """
    head = head.to(device).eval()
    inp = torch.as_tensor(np.asarray(residue_embeddings, np.float32), device=device)
    ig = integrated_gradients(head, inp, steps=steps, use_captum=use_captum)
    result = {"ig": ig.cpu().numpy(), "residue_saliency": residue_saliency(ig)}

    if sae is not None:
        from .concepts import compute_activations

        acts = compute_activations(sae, residue_embeddings, device=device)
        fmap = project_attribution_to_features(ig.cpu().numpy(), acts, sae)
        cmap, cnames = None, None
        if feature_best_concept is not None and concept_names is not None:
            cmap = features_to_concepts(fmap, feature_best_concept, concept_names)
            cnames = list(concept_names)
        result["concept_attribution"] = ConceptAttribution(
            feature_map=fmap, concept_map=cmap, concept_names=cnames
        )
    return result
