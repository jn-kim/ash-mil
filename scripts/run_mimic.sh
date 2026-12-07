#!/bin/bash
# MIMIC model: train on CXR8, then evaluate on the MIMIC held-out set.
# Usage: GPU=0 DATA_ROOT=/path/to/datasets bash scripts/run_mimic.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/common.sh
if [[ -z "${GPU:-}" ]]; then echo "Set GPU explicitly, e.g. GPU=0" >&2; exit 1; fi
RUN="${RUN:-mimic_seed42}"
OUT_DIR="outputs/${RUN}"

# ---- overwrite guard ----
if [[ -d "${OUT_DIR}" && -n "$(ls -A "${OUT_DIR}" 2>/dev/null)" && ! -f "${OUT_DIR}/checkpoint_last.pth" ]]; then
  echo "${OUT_DIR} is non-empty but has no checkpoint_last.pth; refusing to overwrite (set RUN=<new name>)." >&2
  exit 1
fi
mkdir -p "${OUT_DIR}"

# ---- step 1: train ----
if [[ -f "${OUT_DIR}/done.flag" ]]; then
  echo "[1/3] training already finished, skip"
else
  RESUME=()
  if [[ -f "${OUT_DIR}/checkpoint_last.pth" ]]; then RESUME=(--resume "${OUT_DIR}/checkpoint_last.pth"); fi
  echo "[1/3] train ${RUN} on GPU ${GPU} start=$(date '+%F %T')"
  CUDA_VISIBLE_DEVICES="${GPU}" python -u train.py \
    --image_dir "${CXR8_IMAGES}" \
    --prior_dir "${CXR8_PRIORS}" \
    --output_dir "${OUT_DIR}" \
    --seed 42 \
    --loc_val_every_steps 500 \
    ${RESUME[@]+"${RESUME[@]}"}
  touch "${OUT_DIR}/done.flag"
  echo "[1/3] training finished $(date '+%F %T')"
fi

# ---- step 2: evaluate the selected checkpoint ----
if [[ -f "${OUT_DIR}/final_eval/mimic/mimic_evaluation_result_ap.csv" ]]; then
  echo "[2/3] evaluation already finished, skip"
else
  echo "[2/3] evaluate ${OUT_DIR}/checkpoint_best.pth start=$(date '+%F %T')"
  CUDA_VISIBLE_DEVICES="${GPU}" python -u tools/final_eval_ashmil.py \
    --ckpt "${OUT_DIR}/checkpoint_best.pth" \
    --output_dir "${OUT_DIR}" \
    --dataset mimic \
    --mimic_ann "${MIMIC_ANN}" \
    --mimic_prior_dir "${MIMIC_PRIORS}" \
    --mimic_files_root "${MIMIC_FILES}" \
    --mimic_metadata_csv "${MIMIC_META}"
  echo "[2/3] evaluation finished $(date '+%F %T')"
fi

# ---- step 3: results ----
echo "[3/3] results"
python3 tools/print_results.py --dataset mimic --runs "${RUN}=${OUT_DIR}/final_eval"
