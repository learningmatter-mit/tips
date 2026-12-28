#!/usr/bin/env bash
# Evaluate one checkpoint on the MD labels (tips.fit.train.evaluate_md):
#   TIPS_CONFIG=... TIPS_CHECKPOINT=RUN/last TIPS_MD_OUTPUT=RUN/evaluation/md_test.parquet [TIPS_MD_SPLIT=test] \
#     TIPS_FIT_CODE=<snapshot> bash evaluate_md.sh
set -euo pipefail
readonly CODE=${TIPS_FIT_CODE:?TIPS_FIT_CODE: the code snapshot of the build}
export PYTHONPATH=${CODE}/src
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/triton-${SLURM_JOB_ID:-local}}
cd "${CODE}"
"${TIPS_FIT_PYTHON:-python}" -m tips.fit.train.evaluate_md \
  --config "${TIPS_CONFIG:?}" --checkpoint "${TIPS_CHECKPOINT:?}" \
  --output "${TIPS_MD_OUTPUT:?}" --split "${TIPS_MD_SPLIT:-test}"
