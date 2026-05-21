"""Kaggle TPU runner for protein-fitness-concepts.

Clones the repo, validates the package on CPU (pytest + smoke pipeline -> real
numbers), then attempts a genuine sparse-autoencoder training run on the TPU
via torch_xla. Every stage prints clear markers so the kernel log is easy to
debug. Nothing here aborts the kernel: each stage is wrapped so we always get
the full environment picture in one run.
"""

import os
import subprocess
import sys
import traceback

REPO = "https://github.com/xX-its-amit-Xx/protein-fitness-concepts.git"
BRANCH = os.environ.get("PFC_BRANCH", "tpu-kaggle")
WORK = "/kaggle/working/protein-fitness-concepts"


def sh(cmd, **kw):
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, **kw)


def banner(title):
    print("\n" + "=" * 72 + f"\n== {title}\n" + "=" * 72, flush=True)


# ---------------------------------------------------------------------------
banner("0. ENVIRONMENT")
print("python:", sys.version.replace("\n", " "))
for k in ("TPU_NAME", "XRT_TPU_CONFIG", "PJRT_DEVICE", "TPU_PROCESS_ADDRESSES",
          "XLA_USE_BF16", "ISTPUVM"):
    print(f"  env {k} = {os.environ.get(k)!r}")
try:
    import torch
    print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
except Exception as e:
    print("torch import failed:", e)

try:
    import torch_xla  # noqa: F401
    print("torch_xla: PRESENT", torch_xla.__version__)
    HAVE_XLA = True
except Exception as e:
    print("torch_xla: ABSENT ->", repr(e))
    HAVE_XLA = False


# ---------------------------------------------------------------------------
banner("1. CLONE REPO")
sh(f"rm -rf {WORK}")
r = sh(f"git clone --branch {BRANCH} --depth 1 {REPO} {WORK}")
if r.returncode != 0:
    print("CLONE FAILED — aborting.")
    sys.exit(1)
sys.path.insert(0, os.path.join(WORK, "src"))


# ---------------------------------------------------------------------------
banner("2. INSTALL LIGHT DEPS (best-effort)")
# torch / numpy / pandas / sklearn / scipy are preinstalled on Kaggle.
sh(f"{sys.executable} -m pip install -q pytest ruff umap-learn 2>&1 | tail -5")


# ---------------------------------------------------------------------------
banner("3. PYTEST (CPU, must pass)")
try:
    env = dict(os.environ, PYTHONPATH=os.path.join(WORK, "src"))
    sh(f"cd {WORK} && {sys.executable} -m pytest -q", env=env)
except Exception:
    traceback.print_exc()


# ---------------------------------------------------------------------------
banner("4. CPU SMOKE PIPELINE (real numbers)")
try:
    import numpy as np
    from protein_fitness_concepts.embed import get_embedder, stack_residue_embeddings
    from protein_fitness_concepts.benchmark import make_synthetic_assay, evaluate_assays
    from protein_fitness_concepts.train_sae import train_sae, SAEConfig, TrainConfig
    from protein_fitness_concepts.concepts import (
        compute_activations, feature_concept_auroc, align_features_to_concepts,
        build_synthetic_annotations,
    )

    emb = get_embedder("synthetic", embed_dim=320)
    assays = [make_synthetic_assay(seq_len=60, n_variants=200, seed=i) for i in range(4)]
    wt = emb.embed([a.wt_sequence for a in assays])
    X, _ = stack_residue_embeddings(wt)
    sae, hist = train_sae(
        X, SAEConfig(d_in=320, d_hidden=512, k=32),
        TrainConfig(steps=400, batch_size=128, log_every=400, device="cpu"),
        verbose=False,
    )
    acts = compute_activations(sae, X)
    ann = build_synthetic_annotations(acts.shape[0])
    rep = align_features_to_concepts(
        feature_concept_auroc(acts, ann), ann.names, activations=acts, min_active_fraction=1e-3)
    res = evaluate_assays(assays, emb, sae=sae, head_hidden=32, device="cpu", seed=0)
    print(f"[CPU] var_explained={hist['summary']['variance_explained']:.3f} "
          f"dead={hist['summary']['final_dead']}")
    print(f"[CPU] concept mean max-AUROC={rep['mean_max_auroc']:.3f}")
    print(f"[CPU] benchmark Spearman={res['mean_spearman']:.3f} Jaccard={res['mean_jaccard']:.3f}")
    print("[CPU] SMOKE OK")
except Exception:
    traceback.print_exc()


# ---------------------------------------------------------------------------
banner("5. TPU / XLA TRAINING RUN")
if not HAVE_XLA:
    # On a real Kaggle "TPU VM v3-8" image, torch + torch_xla are preinstalled
    # and version-matched, so this block never runs. It only fires when Kaggle
    # served the CPU image (e.g. TPU quota exhausted) — we then try, in order,
    # an exact-version wheel and then the newest available torch_xla.
    import torch
    tv = torch.__version__.split("+")[0]
    idx = "-f https://storage.googleapis.com/libtpu-releases/index.html"
    for spec in (f"'torch_xla[tpu]=={tv}'", "'torch_xla[tpu]'"):
        print(f"torch_xla absent; attempting: pip install {spec}")
        sh(f"{sys.executable} -m pip install -q {spec} {idx} 2>&1 | tail -12")
        try:
            import torch_xla  # noqa: F401
            HAVE_XLA = True
            print("torch_xla now importable:", torch_xla.__version__)
            break
        except Exception as e:
            print("  -> still unavailable:", repr(e))

if HAVE_XLA:
    try:
        import torch_xla.core.xla_model as xm
        dev = xm.xla_device()
        print("XLA device:", dev)
        import numpy as np
        from protein_fitness_concepts.train_sae import train_sae, SAEConfig, TrainConfig
        from protein_fitness_concepts._device import device_summary

        print("device_summary():", device_summary())
        rng = np.random.default_rng(0)
        latents = rng.standard_normal((4000, 24))
        basis = rng.standard_normal((24, 1280))
        Xtpu = (latents @ basis + 0.1 * rng.standard_normal((4000, 1280))).astype("float32")
        sae, hist = train_sae(
            Xtpu,
            SAEConfig(d_in=1280, d_hidden=4096, k=32),
            TrainConfig(steps=500, batch_size=256, log_every=100,
                        resample_every=200, device="xla"),
            verbose=True,
        )
        print("[TPU] summary:", hist["summary"])
        print("[TPU] TRAINING OK")
    except Exception:
        print("[TPU] training raised:")
        traceback.print_exc()
else:
    print("Skipping TPU run (no torch_xla).")

banner("DONE")
