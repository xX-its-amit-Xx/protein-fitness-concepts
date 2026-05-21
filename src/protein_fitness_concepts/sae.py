"""Sparse autoencoder for protein-language-model embeddings.

Implements a Makhzani-style top-k sparse autoencoder (also exposing a plain
L1-penalised variant) with optionally tied decoder weights, decoder-column
normalisation, and "dead feature resampling" following Bricken et al. (2023,
*Towards Monosemanticity*).

The module is pure PyTorch and has no biology dependencies, so it can be
unit-tested and trained on synthetic data without any model download.

References
----------
- Makhzani & Frey (2013), "k-Sparse Autoencoders".
- Bricken et al. (2023), "Towards Monosemanticity: Decomposing Language Models
  with Dictionary Learning" (Anthropic) — dead-feature resampling, Sec. on
  "Neuron Resampling".
- Gao et al. (2024), "Scaling and evaluating sparse autoencoders" — TopK SAEs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SAEConfig:
    """Configuration for :class:`SparseAutoencoder`.

    Parameters
    ----------
    d_in:
        Embedding dimension of the PLM (1280 for ESM-2 ``650M``).
    d_hidden:
        Number of dictionary features. Overcomplete by design; default 4096.
    k:
        Number of features kept active per token in the top-k variant. Ignored
        when ``activation == "relu"``. Default 32 (the spec's starting point).
    activation:
        ``"topk"`` (default) or ``"relu"`` (L1-penalised).
    l1_coeff:
        Coefficient on the L1 sparsity penalty. Used by both variants; for the
        top-k variant it acts as a mild extra regulariser and can be set to 0.
    tied_decoder:
        If True, the decoder weight is the transpose of the encoder weight.
    normalize_decoder:
        If True, decoder columns are renormalised to unit L2 norm after every
        optimiser step (standard SAE practice so that the L1 penalty / feature
        magnitudes are comparable across features).
    """

    d_in: int = 1280
    d_hidden: int = 4096
    k: int = 32
    activation: str = "topk"
    l1_coeff: float = 1e-3
    tied_decoder: bool = False
    normalize_decoder: bool = True

    def __post_init__(self) -> None:
        if self.activation not in ("topk", "relu"):
            raise ValueError(f"activation must be 'topk' or 'relu', got {self.activation!r}")
        if self.activation == "topk" and not (0 < self.k <= self.d_hidden):
            raise ValueError(f"k must be in (0, d_hidden]; got k={self.k}, d_hidden={self.d_hidden}")


def topk_activation(pre_acts: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the top-``k`` ReLU pre-activations per row, zero the rest."""
    relu = F.relu(pre_acts)
    if k >= relu.shape[-1]:
        return relu
    topvals, topidx = relu.topk(k, dim=-1)
    out = torch.zeros_like(relu)
    out.scatter_(-1, topidx, topvals)
    return out


class SparseAutoencoder(nn.Module):
    """Top-k / L1 sparse autoencoder.

    Forward returns a dict with ``pre_acts`` (pre-activation feature codes),
    ``acts`` (post-activation, sparse feature codes) and ``recon`` (the
    reconstruction of the input). A pre-encoder bias (``b_dec``) is subtracted
    from the input and added back at decode time, as in Bricken et al.
    """

    def __init__(self, config: SAEConfig):
        super().__init__()
        self.config = config
        d_in, d_hidden = config.d_in, config.d_hidden

        # Encoder: (d_hidden, d_in)
        self.W_enc = nn.Parameter(torch.empty(d_hidden, d_in))
        self.b_enc = nn.Parameter(torch.zeros(d_hidden))
        # Pre-encoder / decoder bias (the data mean, learned).
        self.b_dec = nn.Parameter(torch.zeros(d_in))

        if config.tied_decoder:
            self.W_dec = None  # decoder is W_enc.T
        else:
            self.W_dec = nn.Parameter(torch.empty(d_in, d_hidden))

        self._init_weights()

        # Buffer tracking how many optimiser steps each feature has been silent.
        self.register_buffer("steps_since_fired", torch.zeros(d_hidden, dtype=torch.long))
        # Input normalisation applied before encoding (set by the trainer).
        # Registered here so checkpoints round-trip through load_state_dict.
        self.register_buffer("input_mean", torch.zeros(d_in))
        self.register_buffer("input_scale", torch.tensor(1.0))

    # ------------------------------------------------------------------ init
    def _init_weights(self) -> None:
        # Kaiming-ish init for the encoder.
        nn.init.kaiming_uniform_(self.W_enc, a=5 ** 0.5)
        if self.W_dec is not None:
            # Initialise decoder as the encoder transpose then normalise columns.
            with torch.no_grad():
                self.W_dec.copy_(self.W_enc.t())
        self.normalize_decoder_()

    # -------------------------------------------------------------- decoder
    def decoder_weight(self) -> torch.Tensor:
        """Return the effective decoder weight ``(d_in, d_hidden)``."""
        if self.config.tied_decoder:
            return self.W_enc.t()
        return self.W_dec

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Renormalise decoder columns to unit L2 norm (in-place)."""
        if not self.config.normalize_decoder:
            return
        W = self.decoder_weight()
        norms = W.norm(dim=0, keepdim=True).clamp_min(1e-8)
        if self.config.tied_decoder:
            # W_dec = W_enc.T, so normalising columns of W_dec == normalising
            # rows of W_enc.
            self.W_enc.div_(norms.t())
        else:
            self.W_dec.div_(norms)

    # -------------------------------------------------------------- forward
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(pre_acts, acts)`` for input ``x`` of shape ``(N, d_in)``."""
        centered = x - self.b_dec
        pre_acts = F.linear(centered, self.W_enc, self.b_enc)
        if self.config.activation == "topk":
            acts = topk_activation(pre_acts, self.config.k)
        else:
            acts = F.relu(pre_acts)
        return pre_acts, acts

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return F.linear(acts, self.decoder_weight()) + self.b_dec

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        pre_acts, acts = self.encode(x)
        recon = self.decode(acts)
        return {"pre_acts": pre_acts, "acts": acts, "recon": recon}

    # ----------------------------------------------------------------- loss
    def loss(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute reconstruction + sparsity loss and useful diagnostics.

        Returns a dict of scalar tensors: ``loss`` (total), ``mse``,
        ``l1`` (mean L1 of activations), ``l0`` (mean number of active
        features per token), and ``fired`` (per-feature bool of whether the
        feature was active anywhere in the batch).
        """
        out = self.forward(x)
        acts, recon = out["acts"], out["recon"]

        mse = F.mse_loss(recon, x)
        l1 = acts.abs().sum(dim=-1).mean()
        total = mse + self.config.l1_coeff * l1

        with torch.no_grad():
            l0 = (acts > 0).float().sum(dim=-1).mean()
            fired = (acts > 0).any(dim=0)
        return {"loss": total, "mse": mse, "l1": l1, "l0": l0, "fired": fired}

    # ------------------------------------------------------- dead features
    @torch.no_grad()
    def update_firing_stats(self, fired: torch.Tensor) -> None:
        """Increment the silent-step counter, resetting features that fired.

        Uses ``torch.where`` rather than boolean-mask in-place assignment so the
        op has a static shape and runs on XLA/TPU without recompilation.
        """
        incremented = self.steps_since_fired + 1
        self.steps_since_fired = torch.where(
            fired.to(self.steps_since_fired.device),
            torch.zeros_like(self.steps_since_fired),
            incremented,
        )

    @torch.no_grad()
    def dead_feature_mask(self, dead_steps: int) -> torch.Tensor:
        """Boolean mask of features silent for at least ``dead_steps`` steps."""
        return self.steps_since_fired >= dead_steps

    def num_dead_features(self, dead_steps: int) -> int:
        return int(self.dead_feature_mask(dead_steps).sum().item())

    def state_summary(self) -> dict:
        return {"config": asdict(self.config), "num_params": sum(p.numel() for p in self.parameters())}


@torch.no_grad()
def resample_dead_features(
    sae: SparseAutoencoder,
    inputs: torch.Tensor,
    dead_mask: torch.Tensor,
    optimizer: torch.optim.Optimizer | None = None,
    encoder_scale: float = 0.2,
) -> int:
    """Resample dead features following Bricken et al. (2023).

    For each dead feature we:

    1. Compute the per-example reconstruction loss on ``inputs``.
    2. Sample input vectors with probability proportional to that squared loss
       (so we re-aim dead features at currently poorly-reconstructed inputs).
    3. Set the dead feature's **decoder** column to the (centred, unit-norm)
       sampled input, and its **encoder** row to the same direction scaled by
       ``encoder_scale`` times the mean norm of the *alive* encoder rows.
    4. Zero the dead feature's encoder bias.
    5. Reset the corresponding Adam optimiser moments to zero (if an optimiser
       is supplied), so the freshly-initialised feature is not immediately
       crushed by stale momentum.

    Returns the number of features that were resampled.
    """
    n_dead = int(dead_mask.sum().item())
    if n_dead == 0:
        return 0

    device = sae.W_enc.device
    inputs = inputs.to(device)

    # 1. per-example reconstruction loss
    out = sae.forward(inputs)
    per_example_loss = (out["recon"] - inputs).pow(2).mean(dim=-1)  # (N,)
    probs = per_example_loss / per_example_loss.sum().clamp_min(1e-12)

    # 2. sample inputs (with replacement) for each dead feature
    n_samples = inputs.shape[0]
    if n_samples == 0:
        return 0
    idx = torch.multinomial(probs, num_samples=n_dead, replacement=True)
    sampled = inputs[idx] - sae.b_dec  # centre like the encoder does
    directions = F.normalize(sampled, dim=-1)  # unit-norm directions (n_dead, d_in)

    dead_idx = torch.nonzero(dead_mask, as_tuple=False).squeeze(-1)
    alive_mask = ~dead_mask
    if alive_mask.any():
        alive_enc_norm = sae.W_enc[alive_mask].norm(dim=-1).mean()
    else:
        alive_enc_norm = sae.W_enc.norm(dim=-1).mean()

    # 3. decoder columns <- directions
    if sae.config.tied_decoder:
        sae.W_enc[dead_idx] = directions * (encoder_scale * alive_enc_norm)
    else:
        sae.W_dec[:, dead_idx] = directions.t()
        # encoder rows <- scaled directions
        sae.W_enc[dead_idx] = directions * (encoder_scale * alive_enc_norm)

    # 4. zero encoder bias for resampled features
    sae.b_enc[dead_idx] = 0.0

    # 5. reset optimiser state for the touched parameters
    if optimizer is not None:
        _reset_optimizer_state(optimizer, sae, dead_idx)

    # the resampled features count as freshly fired
    sae.steps_since_fired[dead_idx] = 0
    return n_dead


def _reset_optimizer_state(
    optimizer: torch.optim.Optimizer,
    sae: SparseAutoencoder,
    dead_idx: torch.Tensor,
) -> None:
    """Zero Adam moment estimates for rows/cols of resampled features."""
    params_rows = {id(sae.W_enc): ("row", dead_idx), id(sae.b_enc): ("vec", dead_idx)}
    if not sae.config.tied_decoder and sae.W_dec is not None:
        params_rows[id(sae.W_dec)] = ("col", dead_idx)

    for group in optimizer.param_groups:
        for p in group["params"]:
            key = id(p)
            if key not in params_rows:
                continue
            state = optimizer.state.get(p, None)
            if not state:
                continue
            kind, idx = params_rows[key]
            for mkey in ("exp_avg", "exp_avg_sq"):
                if mkey not in state:
                    continue
                m = state[mkey]
                if kind == "row":
                    m[idx] = 0.0
                elif kind == "vec":
                    m[idx] = 0.0
                elif kind == "col":
                    m[:, idx] = 0.0
