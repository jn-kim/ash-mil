#!/bin/bash
# Shared dataset paths. Set DATA_ROOT (or override any single path) before calling the scripts.
#   DATA_ROOT/CXR8/images, DATA_ROOT/CXR8/cxas_mask_36                  (NIH ChestX-ray14 + 36x36 priors)
#   data/mimic/annotations/221v2hiqualnihsplit.json                     (MIMIC held-out boxes, see README; or MIMIC_ANN=...)
#   DATA_ROOT/mimic-cxr-jpg/{files, cxas_mask_36, mimic-cxr-2.0.0-metadata.csv}
if [[ -z "${DATA_ROOT:-}" ]]; then echo "Set DATA_ROOT, e.g. DATA_ROOT=/path/to/datasets" >&2; exit 1; fi
CXR8_IMAGES="${CXR8_IMAGES:-${DATA_ROOT}/CXR8/images}"
CXR8_PRIORS="${CXR8_PRIORS:-${DATA_ROOT}/CXR8/cxas_mask_36}"
MIMIC_ANN="${MIMIC_ANN:-data/mimic/annotations/221v2hiqualnihsplit.json}"
MIMIC_PRIORS="${MIMIC_PRIORS:-${DATA_ROOT}/mimic-cxr-jpg/cxas_mask_36}"
MIMIC_FILES="${MIMIC_FILES:-${DATA_ROOT}/mimic-cxr-jpg/files}"
MIMIC_META="${MIMIC_META:-${DATA_ROOT}/mimic-cxr-jpg/mimic-cxr-2.0.0-metadata.csv}"
export TORCH_SHARING_STRATEGY="${TORCH_SHARING_STRATEGY:-file_system}"
# The Python environment from requirements.txt must be active, e.g. `conda activate ash-mil`.
if ! python -c "import rad_dino, pycocotools" 2>/dev/null; then
  echo "Python env missing rad_dino/pycocotools: activate the project environment first (see README)." >&2; exit 1
fi
