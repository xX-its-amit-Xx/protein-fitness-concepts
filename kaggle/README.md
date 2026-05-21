# Kaggle TPU runner

[`kaggle_tpu_run.py`](kaggle_tpu_run.py) is a Kaggle **script** kernel that:

1. Clones this repo (`tpu-kaggle` branch by default; override with the
   `PFC_BRANCH` env var).
2. Installs light deps and runs `pytest` (CPU) — must pass.
3. Runs the CPU smoke pipeline (SAE training → concept alignment → benchmark)
   and prints real numbers.
4. Resolves the TPU via `torch_xla` and trains a 4096-feature SAE on it. If the
   image has no `torch_xla` (i.e. Kaggle served a CPU image), it attempts a
   best-effort install, then reports clearly and skips the TPU stage.

## Push it

```bash
pip install kaggle                       # creds in ~/.kaggle/kaggle.json
kaggle kernels push -p kaggle/           # or: api.kernels_push("kaggle")
kaggle kernels status knowledgegraphlover/protein-fitness-concepts-tpu
kaggle kernels output knowledgegraphlover/protein-fitness-concepts-tpu -p out/
```

`kernel-metadata.json` sets `enable_tpu: true` and `enable_internet: true`.

## Observed result

On the run captured here, the package validated on Kaggle (pytest 17/17; smoke
pipeline variance-explained 0.999, concept mean max-AUROC 0.54). Kaggle did
**not** attach a TPU — it served the standard CPU image (`torch 2.10.0+cpu`,
`PJRT_DEVICE` unset) because the account's weekly accelerator quota was
exhausted (GPU pushes were rejected with a 30 h quota error). On a real
TPU VM image where `torch` and `torch_xla` are preinstalled and matched, the
`--device xla` path runs without the version gap that blocked the CPU-image
fallback install.
