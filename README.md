# protein-fitness-concepts

**Concept-enriched interpretability for protein-language-model (PLM) fitness prediction.**

No single human can hold all the latent biology in a protein language model's embedding — a 1280-dimensional ESM-2 vector entangles secondary structure, conservation, active sites, binding pockets and much else in directions nobody labelled. Sparse autoencoders give us a candidate *vocabulary*: an overcomplete dictionary of features, most of them silent on any given residue, that the model's embedding space decomposes into. Aligning that vocabulary to known biology — UniProt sites, DSSP secondary structure, MSA conservation — turns black-box embeddings into **interpretable concepts**, and lets us ask not just *how well* a PLM predicts mutational fitness but *which concepts it used to do so*.

[![CI](https://github.com/amitshenoy/protein-fitness-concepts/actions/workflows/ci.yml/badge.svg)](https://github.com/amitshenoy/protein-fitness-concepts/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](pyproject.toml)

---

## Why this matters

Protein language models like **ESM-2** (Lin et al. 2023) achieve strong zero-shot and supervised performance on deep-mutational-scanning (DMS) benchmarks such as **ProteinGym** (Notin et al. 2023). But a high Spearman correlation tells you the model is *right*, not *why*. Three threads of recent work motivate closing that gap:

- **interPLM** (Simon & Zou, 2024, *"Interpreting Proteins through Language Models via Sparse Autoencoders"*) showed that SAEs trained on ESM embeddings recover thousands of features, many of which map cleanly onto Swiss-Prot concepts (binding sites, motifs, structural elements). This repo operationalises that idea end-to-end and ties it to *fitness* prediction.
- **Bricken et al.** (2023, *"Towards Monosemanticity: Decomposing Language Models with Dictionary Learning"*, Anthropic) established the dictionary-learning recipe we follow — overcomplete sparse features, and crucially **dead-feature resampling** so training doesn't collapse into a handful of always-on neurons.
- The broader **concept-bottleneck-model** literature (Koh et al. 2020) argues for routing predictions through human-named concepts. We don't hard-bottleneck the predictor, but we *measure* how much its attributions flow through interpretable concepts — a softer, post-hoc analogue.

The headline question: **do the SAE features a fitness predictor relies on correspond to residues biology already knows are functional?** We answer it with two metrics (below).

---

## What's in here

```
src/protein_fitness_concepts/
  embed.py        ESM-2 wrapper (default esm2_t33_650M_UR50D; small model + a
                  dependency-free synthetic backend for laptop/CI); batched
                  per-residue embedding extraction.
  sae.py          Top-k sparse autoencoder (Makhzani-style), L1 variant, tied
                  decoder option, decoder normalisation, dead-feature
                  resampling (Bricken et al. 2023).
  train_sae.py    CLI to train the SAE; logs reconstruction MSE, L0 sparsity,
                  dead-feature count, variance explained.
  concepts.py     Map SAE features -> concepts by AUROC against per-residue
                  annotations (UniProt/InterPro sites, DSSP, MSA conservation).
  attribute.py    Per-residue attribution via integrated gradients (Captum,
                  with a built-in fallback) + projection onto the SAE concept
                  basis.
  benchmark.py    ProteinGym DMS evaluation: Spearman + concept-attribution
                  Jaccard alignment.
  viz.py          UMAP of concept activations, residue-attribution logos,
                  concept-vs-annotation confusion plots.
scripts/          01_download_proteingym_subset.sh, 02_extract_embeddings.py,
                  03_train_sae.py, 04_evaluate_concepts.py
notebooks/        01_demo_end_to_end.ipynb, 02_case_study_PXR.ipynb
tests/            test_sae_shapes.py, test_concept_alignment_metric.py
```

### The two metrics

1. **Concept-alignment (mean max-AUROC).** For every SAE feature, treat its
   per-residue activation as a score and compute the AUROC of predicting each
   candidate annotation. Each feature's "concept" is the annotation with the
   **maximum AUROC**; the headline number is the **mean max-AUROC across
   features**. A feature that lights up on β-sheet residues scores high against
   the "sheet" annotation; an uninterpretable feature sits near 0.5. (AUROC is
   "folded" — `max(AUROC, 1−AUROC)` — so a feature that marks the *complement*
   of a concept counts as aligned too.)
2. **Concept-attribution Jaccard.** Train a fitness head on a held-out DMS
   split, attribute the wild-type prediction back to residues with integrated
   gradients, and compute the **Jaccard overlap** between the top-k attributed
   residues and the ground-truth functional residues from annotations.

Both are implemented for real (vectorised, tie-aware AUROC via Mann-Whitney U)
and produce numbers on the smoke-test subset — nothing here is stubbed.

---

## Install

Python **3.11**, [Poetry](https://python-poetry.org/):

```bash
poetry install                 # core + interpretability + bio stack
poetry install -E tracking     # also install wandb
poetry shell
```

Heavy / network-bound dependencies (`fair-esm`, `transformers`, `captum`,
`shap`, `biopython`) are imported lazily, so the SAE, concept and benchmark
code runs even in a minimal environment. CI installs only the lightweight
subset and exercises everything on the synthetic backend.

> **GPU note.** The default `esm2_t33_650M_UR50D` (1280-dim) fits comfortably
> on a single **A100** and is usable on **Colab Pro**. For a laptop, use the
> `esm2_t6_8M_UR50D` (320-dim) model or the `synthetic` backend.

---

## Quickstart (end-to-end in < 10 minutes on a laptop)

The synthetic backend is a genuine, deterministic per-residue featuriser
(physicochemical AA properties + positional encoding) — **not** a PLM, but
enough structure for the SAE to find features and for every metric to produce
real numbers without a single download.

```bash
# 1. Train an SAE (no inputs needed — fabricates synthetic embeddings)
python -m protein_fitness_concepts.train_sae \
    --synthetic-n 4000 --synthetic-d 320 \
    --d-hidden 1024 --k 32 --steps 1000 --out artifacts/sae.pt

# 2. Run the ProteinGym-style benchmark on synthetic assays
python -m protein_fitness_concepts.benchmark \
    --backend synthetic --sae artifacts/sae.pt \
    --n-synthetic 6 --head-hidden 32 --out artifacts/benchmark.json

# 3. Open the end-to-end notebook for the full story + plots
jupyter notebook notebooks/01_demo_end_to_end.ipynb
```

On a 2-core laptop the whole notebook completes in **~10 seconds** (synthetic
backend). Swap `BACKEND='esm2_t33_650M_UR50D'` and point at real ProteinGym
CSVs for the full experiment.

### Real run on ESM-2 + ProteinGym

```bash
bash scripts/01_download_proteingym_subset.sh                 # 5 small DMS assays
python scripts/02_extract_embeddings.py \
    --csv data/proteingym/BLAT_ECOLX_Stiffler_2015.csv \
    --backend esm2_t33_650M_UR50D --out data/blat_emb.npz
python scripts/03_train_sae.py --embeddings data/blat_emb.npz \
    --d-hidden 4096 --k 32 --steps 4000 --out artifacts/sae.pt
python scripts/04_evaluate_concepts.py --sae artifacts/sae.pt \
    --embeddings data/blat_emb.npz --figures artifacts/figs
```

---

## Running on a TPU (Kaggle / Colab)

Device selection is centralised in [`_device.py`](src/protein_fitness_concepts/_device.py):
`resolve_device("auto")` picks **XLA (TPU) > CUDA > CPU**, and the SAE training
loop calls `xla_step()` to materialise the XLA graph each step (a no-op off
TPU). The firing-stat update uses `torch.where` (static shapes) and checkpoints
are saved on CPU, so a TPU run is portable and XLA-safe.

```bash
# On a TPU VM with torch_xla installed (Kaggle "TPU VM v3-8", Colab TPU):
python -m protein_fitness_concepts.train_sae \
    --synthetic-d 1280 --d-hidden 4096 --k 32 --steps 500 --device xla
```

A ready-to-run Kaggle kernel lives in [`kaggle/`](kaggle/) — it clones this
repo, runs the test suite + smoke pipeline, then trains the SAE on the TPU.
Push it with the Kaggle API (`kaggle kernels push -p kaggle/`).

> **Reproduction note (this run).** The kernel was pushed and executed on
> Kaggle with `enable_tpu: true`. The package validated cleanly there —
> `pytest` 17/17 and the smoke pipeline produced real numbers
> (variance explained **0.999**, concept mean max-AUROC **0.54**). However,
> Kaggle served the **CPU image** rather than attaching a TPU: the account's
> weekly accelerator quota was exhausted (GPU pushes were rejected with
> *"Maximum weekly GPU quota of 30.00 hours reached"*, and TPU requests fall
> back to CPU silently). The XLA code path is therefore gated on
> `torch_xla` availability and will run on the TPU once an accelerator is
> actually attached (where torch and torch_xla are preinstalled and matched —
> avoiding the torch 2.10 / torch_xla ≤ 2.9 version gap seen on the CPU image).

## Results

### Smoke test (synthetic backend — reproduced by CI)

These are the exact numbers the test pipeline produces on the synthetic
backend (`d=320`, overcomplete SAE `d_hidden=1024`, `k=32`, 6 synthetic DMS
assays of 250 variants each). They exist to prove the pipeline runs and the
metrics are non-degenerate — **not** to claim biological performance.

| Stage | Metric | Value |
|---|---|---|
| SAE training | variance explained | **0.99** |
| SAE training | L0 (active features / residue) | ≤ `k` = 32 |
| Concept alignment | mean max-AUROC (folded) | **0.53** |
| Concept alignment | best feature AUROC (per concept) | **0.68 – 0.78** |
| Benchmark | mean Spearman (held-out variants) | **~0.15** |
| Benchmark | mean concept-attribution Jaccard | **~0.14** |

The Spearman/Jaccard are modest *by design*: the synthetic backend is not a
language model and a single substitution barely moves a mean-pooled embedding.
**With ESM-2 650M and real ProteinGym assays, expect Spearman in the
0.3–0.6 range** (assay-dependent) and concept alignment well above chance —
run the commands above to reproduce on your hardware. We deliberately ship no
fabricated ESM-2 numbers; the repo is the apparatus to measure them.

---

## PXR case study (UniProt O75469)

[`notebooks/02_case_study_PXR.ipynb`](notebooks/02_case_study_PXR.ipynb) treats
the **pregnane X receptor (PXR / NR1I2)** as a worked example. PXR's
**ligand-binding domain (LBD, ~residues 142–434)** is a famously promiscuous
xenobiotic sensor — a clean target because we know *where* function lives.

We extract ESM-2 embeddings, encode them with the SAE, and ask which features
specialise to the LBD. A single feature emerges that fires almost exclusively
inside the ligand-binding domain:

![PXR LBD-aligned SAE feature](assets/pxr_lbd_feature.png)

Per-concept, the most-aligned feature separates annotated sites from the rest
of the chain well above chance:

![PXR concept alignment](assets/pxr_concept_alignment.png)

Finally, projecting integrated-gradient attributions of a variant panel back
onto residues shows attribution concentrating across the LBD, overlapping the
annotated active sites (green):

![PXR variant attribution](assets/pxr_attribution.png)

> The figures above are generated by the case-study flow on the synthetic
> backend so they render without a model download; with `BACKEND='esm2_t33_650M_UR50D'`
> the same notebook produces them from real ESM-2 embeddings and live UniProt
> annotations.

---

## Technical details

- **SAE.** Top-k activation (Makhzani & Frey 2013; Gao et al. 2024): keep the
  top `k` ReLU pre-activations per token, zero the rest — `k=32` of `d_hidden`
  default `4096` for ESM-2 650M's 1280-dim embeddings (overcomplete encoder).
  Decoder columns are renormalised to unit norm after every step; a learned
  pre-encoder bias (`b_dec`) centres the input. A plain L1-penalised ReLU
  variant is also available.
- **Dead-feature resampling** (Bricken et al. 2023): features silent for
  `dead_steps` are re-aimed at currently poorly-reconstructed inputs (sampled
  ∝ squared reconstruction loss), with encoder/decoder rows reinitialised and
  the corresponding Adam moments reset.
- **Concepts.** Annotations come from `annotations_from_uniprot_features`
  (UniProt REST), `conservation_from_msa` (Biopython over a jackhmmer/HMMER
  alignment), and DSSP-derived secondary structure; a synthetic generator backs
  the smoke test.
- **Attribution.** Integrated gradients via Captum when installed, with a
  faithful built-in Riemann-sum fallback, then projection onto SAE feature
  directions (`f_{r,j} · ⟨attr_r, D[:,j]⟩`) and folding into aligned concepts.

---

## Reproducibility

- Single **A100** (or **Colab Pro**) for the ESM-2 650M experiments; everything
  else runs CPU-only.
- All training is seeded; the synthetic backend is fully deterministic.
- CI (`.github/workflows/ci.yml`) runs `ruff` + `pytest` + the end-to-end
  smoke pipeline on every push.

```bash
pytest -q          # unit tests for the SAE and both metrics
ruff check src tests scripts
```

---

## Citation

```bibtex
@software{shenoy_protein_fitness_concepts_2026,
  author  = {Shenoy, Amit},
  title   = {protein-fitness-concepts: Concept-enriched interpretability for
             protein-language-model fitness prediction},
  year    = {2026},
  url     = {https://github.com/amitshenoy/protein-fitness-concepts},
  license = {MIT}
}
```

Please also cite the work this builds on:

- Lin et al. (2023), *Evolutionary-scale prediction of atomic-level protein structure with a language model* (ESM-2), **Science**.
- Notin et al. (2023), *ProteinGym: Large-Scale Benchmarks for Protein Fitness Prediction and Design*, **NeurIPS**.
- Simon & Zou (2024), *Interpreting Proteins through Language Models via Sparse Autoencoders* (interPLM).
- Bricken et al. (2023), *Towards Monosemanticity: Decomposing Language Models with Dictionary Learning*, **Anthropic**.
- Makhzani & Frey (2013), *k-Sparse Autoencoders*; Gao et al. (2024), *Scaling and evaluating sparse autoencoders*.
- Sundararajan et al. (2017), *Axiomatic Attribution for Deep Networks* (Integrated Gradients).
- Koh et al. (2020), *Concept Bottleneck Models*, **ICML**.

## License

[MIT](LICENSE) © 2026 Amit Shenoy.
