"""Train a sparse autoencoder on PLM per-residue embeddings.

Usage (CLI)::

    python -m protein_fitness_concepts.train_sae \
        --embeddings data/embeddings.npy \
        --d-hidden 4096 --k 32 --steps 2000 \
        --out artifacts/sae.pt

If ``--embeddings`` is omitted the trainer fabricates a small synthetic
embedding matrix so the command runs end-to-end with no inputs (handy for a
smoke test). Logs reconstruction MSE, L0 sparsity and the dead-feature count
every ``--log-every`` steps; optional Weights & Biases logging via ``--wandb``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from ._device import device_summary, resolve_device, xla_step
from .sae import SAEConfig, SparseAutoencoder, resample_dead_features


@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 256
    lr: float = 1e-3
    log_every: int = 100
    # dead-feature handling
    dead_steps: int = 200          # silent for this many steps => "dead"
    resample_every: int = 500      # attempt resampling at this cadence
    resample_batch: int = 1024     # inputs used to re-aim dead features
    normalize_inputs: bool = True  # subtract mean / scale to unit RMS norm
    seed: int = 0
    device: str | None = None


class EmbeddingDataset:
    """Thin wrapper that yields random minibatches from an ``(N, d)`` matrix."""

    def __init__(self, embeddings: np.ndarray, device: str, seed: int = 0):
        self.x = torch.as_tensor(np.asarray(embeddings, dtype=np.float32), device=device)
        self.n, self.d = self.x.shape
        self.g = torch.Generator(device="cpu").manual_seed(seed)

    def sample(self, batch_size: int) -> torch.Tensor:
        idx = torch.randint(0, self.n, (min(batch_size, self.n),), generator=self.g)
        # advanced indexing requires the index on the same device as the data
        return self.x[idx.to(self.x.device)]


def _normalize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Center by mean and scale so the mean row-norm is sqrt(d) (standard SAE
    preprocessing). Returns the normalised data, the mean, and the scale."""
    mean = x.mean(axis=0, keepdims=True)
    centered = x - mean
    rms = np.sqrt((centered ** 2).sum(axis=1).mean()) + 1e-8
    scale = np.sqrt(x.shape[1]) / rms
    return (centered * scale).astype(np.float32), mean.astype(np.float32), float(scale)


def train_sae(
    embeddings: np.ndarray,
    sae_config: SAEConfig,
    train_config: TrainConfig,
    use_wandb: bool = False,
    verbose: bool = True,
) -> tuple[SparseAutoencoder, dict]:
    """Train an SAE and return ``(model, history)``.

    ``history`` is a dict with per-log-step lists of ``step``, ``mse``,
    ``l0``, ``l1``, ``dead`` plus the final summary metrics.
    """
    torch.manual_seed(train_config.seed)
    np.random.seed(train_config.seed)
    device = resolve_device(train_config.device)
    if verbose:
        print(f"[train_sae] device: {device_summary()}")

    x = np.asarray(embeddings, dtype=np.float32)
    if train_config.normalize_inputs:
        x_norm, mean, scale = _normalize(x)
    else:
        x_norm, mean, scale = x, np.zeros((1, x.shape[1]), np.float32), 1.0

    ds = EmbeddingDataset(x_norm, device=device, seed=train_config.seed)
    if sae_config.d_in != ds.d:
        sae_config = SAEConfig(**{**asdict(sae_config), "d_in": ds.d})

    sae = SparseAutoencoder(sae_config).to(device)
    # initialise decoder bias to the (normalised) data mean
    with torch.no_grad():
        sae.b_dec.copy_(torch.as_tensor(x_norm.mean(axis=0), device=device))

    opt = torch.optim.Adam(sae.parameters(), lr=train_config.lr, betas=(0.9, 0.999))

    run = None
    if use_wandb:
        try:
            import wandb

            run = wandb.init(project="protein-fitness-concepts", config={
                **asdict(sae_config), **asdict(train_config)})
        except Exception as e:  # pragma: no cover - optional dependency
            print(f"[train_sae] wandb unavailable ({e}); continuing without it.")

    history = {"step": [], "mse": [], "l1": [], "l0": [], "dead": []}
    t0 = time.time()

    for step in range(1, train_config.steps + 1):
        batch = ds.sample(train_config.batch_size)
        out = sae.loss(batch)
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        # remove the gradient component parallel to decoder directions so the
        # unit-norm constraint stays well-conditioned (Bricken et al. trick)
        opt.step()
        sae.normalize_decoder_()
        sae.update_firing_stats(out["fired"])
        # materialise the XLA graph once per step (no-op off TPU)
        xla_step()

        if step % train_config.resample_every == 0:
            dead_mask = sae.dead_feature_mask(train_config.dead_steps)
            if dead_mask.any():
                resample_batch = ds.sample(train_config.resample_batch)
                n = resample_dead_features(sae, resample_batch, dead_mask, optimizer=opt)
                if verbose and n:
                    print(f"[train_sae] step {step}: resampled {n} dead features")

        if step % train_config.log_every == 0 or step == 1:
            dead = sae.num_dead_features(train_config.dead_steps)
            mse_v = float(out["mse"].detach())
            l1_v = float(out["l1"].detach())
            l0_v = float(out["l0"].detach())
            history["step"].append(step)
            history["mse"].append(mse_v)
            history["l1"].append(l1_v)
            history["l0"].append(l0_v)
            history["dead"].append(dead)
            if verbose:
                print(
                    f"[train_sae] step {step:>5} | mse {mse_v:.4f} "
                    f"| L0 {l0_v:.1f} | L1 {l1_v:.2f} "
                    f"| dead {dead}/{sae_config.d_hidden}"
                )
            if run is not None:
                run.log({"step": step, "mse": mse_v, "l0": l0_v, "l1": l1_v, "dead": dead})

    # final variance-explained on a held-out-ish full pass
    with torch.no_grad():
        full = torch.as_tensor(x_norm, device=device)
        recon = sae.forward(full)["recon"]
        resid_var = (full - recon).pow(2).sum()
        total_var = (full - full.mean(0, keepdim=True)).pow(2).sum()
        var_explained = float(1.0 - resid_var / total_var.clamp_min(1e-12))

    summary = {
        "final_mse": history["mse"][-1] if history["mse"] else None,
        "final_l0": history["l0"][-1] if history["l0"] else None,
        "final_dead": history["dead"][-1] if history["dead"] else None,
        "variance_explained": var_explained,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    history["summary"] = summary
    # store normalisation so embeddings can be reproduced at inference time
    with torch.no_grad():
        sae.input_mean.copy_(torch.as_tensor(mean.squeeze(0), device=device))
        sae.input_scale.copy_(torch.tensor(float(scale), device=device))
    if verbose:
        print(f"[train_sae] done: {summary}")
    if run is not None:
        run.summary.update(summary)
        run.finish()
    return sae, history


def save_sae(sae: SparseAutoencoder, history: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # move to CPU first so checkpoints from a TPU/XLA run are portable
    cpu_state = {k: v.detach().cpu() for k, v in sae.state_dict().items()}
    torch.save(
        {
            "state_dict": cpu_state,
            "config": asdict(sae.config),
            "history": history,
        },
        path,
    )


def load_sae(path: str | Path, map_location: str = "cpu") -> tuple[SparseAutoencoder, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    sae = SparseAutoencoder(SAEConfig(**ckpt["config"]))
    sae.load_state_dict(ckpt["state_dict"])
    sae.eval()
    return sae, ckpt.get("history", {})


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train a sparse autoencoder on PLM embeddings.")
    p.add_argument("--embeddings", type=str, default=None,
                   help=".npy/.npz of shape (N, d). If omitted, synthetic data is used.")
    p.add_argument("--out", type=str, default="artifacts/sae.pt")
    p.add_argument("--d-hidden", type=int, default=4096)
    p.add_argument("--k", type=int, default=32)
    p.add_argument("--activation", choices=["topk", "relu"], default="topk")
    p.add_argument("--l1-coeff", type=float, default=1e-3)
    p.add_argument("--tied-decoder", action="store_true")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dead-steps", type=int, default=200)
    p.add_argument("--resample-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synthetic-n", type=int, default=4000,
                   help="rows of synthetic data when --embeddings is omitted")
    p.add_argument("--synthetic-d", type=int, default=320,
                   help="dim of synthetic data when --embeddings is omitted")
    args = p.parse_args(argv)

    if args.embeddings:
        arr = np.load(args.embeddings)
        emb = arr["embeddings"] if hasattr(arr, "files") and "embeddings" in arr.files else arr
        emb = np.asarray(emb, dtype=np.float32)
    else:
        rng = np.random.default_rng(args.seed)
        # low-rank + noise: structured enough that an SAE finds real features
        latents = rng.standard_normal((args.synthetic_n, 24))
        basis = rng.standard_normal((24, args.synthetic_d))
        emb = (latents @ basis + 0.1 * rng.standard_normal((args.synthetic_n, args.synthetic_d)))
        emb = emb.astype(np.float32)
        print(f"[train_sae] no --embeddings given; using synthetic data {emb.shape}")

    sae_config = SAEConfig(
        d_in=emb.shape[1],
        d_hidden=args.d_hidden,
        k=args.k,
        activation=args.activation,
        l1_coeff=args.l1_coeff,
        tied_decoder=args.tied_decoder,
    )
    train_config = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        dead_steps=args.dead_steps,
        resample_every=args.resample_every,
        log_every=args.log_every,
        device=args.device,
        seed=args.seed,
    )
    sae, history = train_sae(emb, sae_config, train_config, use_wandb=args.wandb)
    save_sae(sae, history, args.out)
    print(f"[train_sae] saved checkpoint -> {args.out}")
    print(json.dumps(history["summary"], indent=2))


if __name__ == "__main__":
    main()
