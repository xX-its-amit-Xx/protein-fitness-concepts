#!/usr/bin/env bash
# Download a small subset of ProteinGym substitution DMS assays for the smoke test.
#
# ProteinGym (Notin et al. 2023) hosts the substitution benchmark as a zip of
# per-assay CSVs. We pull the index, then fetch a handful of small assays into
# data/proteingym/. Override the assay list with $ASSAYS (space-separated).
#
# Usage:
#   bash scripts/01_download_proteingym_subset.sh
#   ASSAYS="BLAT_ECOLX_Stiffler_2015 PXR_test" bash scripts/01_download_proteingym_subset.sh
set -euo pipefail

DATA_DIR="${DATA_DIR:-data/proteingym}"
SUBSET_ZIP_URL="${SUBSET_ZIP_URL:-https://marks.hms.harvard.edu/proteingym/DMS_ProteinGym_substitutions.zip}"
mkdir -p "${DATA_DIR}"

# A small, fast default subset (single-domain proteins, modest variant counts).
DEFAULT_ASSAYS=(
  "BLAT_ECOLX_Stiffler_2015"
  "CALM1_HUMAN_Weile_2017"
  "DLG4_RAT_McLaughlin_2012"
  "GFP_AEQVI_Sarkisyan_2016"
  "PABP_YEAST_Melamed_2013"
)
read -r -a ASSAY_LIST <<< "${ASSAYS:-${DEFAULT_ASSAYS[*]}}"

echo "[01] Target directory: ${DATA_DIR}"
echo "[01] Assays: ${ASSAY_LIST[*]}"

ZIP_PATH="${DATA_DIR}/DMS_ProteinGym_substitutions.zip"
if [[ ! -f "${ZIP_PATH}" ]]; then
  echo "[01] Downloading full substitution archive (this is large ~1GB)..."
  echo "     If you only want the smoke test, you can instead drop any ProteinGym"
  echo "     assay CSVs directly into ${DATA_DIR}/ and skip this download."
  curl -L --fail -o "${ZIP_PATH}" "${SUBSET_ZIP_URL}"
fi

echo "[01] Extracting requested assays..."
for assay in "${ASSAY_LIST[@]}"; do
  if unzip -o "${ZIP_PATH}" "*${assay}*.csv" -d "${DATA_DIR}" >/dev/null 2>&1; then
    echo "  + ${assay}"
  else
    echo "  ! ${assay} not found in archive (skipping)"
  fi
done

echo "[01] Done. CSVs are in ${DATA_DIR}/"
echo "[01] NOTE: no network? Use the synthetic backend instead:"
echo "       python -m protein_fitness_concepts.benchmark --backend synthetic"
