#!/usr/bin/env bash
# Benchmark one checkpoint (tips.fit.train.benchmark):
#   TIPS_CONFIG=... TIPS_CHECKPOINT=RUN/last TIPS_BENCHMARK_MAX_ATOM_QUERIES=N TIPS_FIT_CODE=<snapshot> \
#     [TIPS_BENCHMARK_OUTPUT=RUN/benchmark] bash benchmark.sh
set -euo pipefail
readonly CODE=${TIPS_FIT_CODE:?TIPS_FIT_CODE: the code snapshot of the build}
readonly CHECKPOINT=${TIPS_CHECKPOINT:?set TIPS_CHECKPOINT to RUN/last}
readonly OUTPUT=${TIPS_BENCHMARK_OUTPUT:-$(dirname -- "${CHECKPOINT}")/benchmark}
export PYTHONPATH=${CODE}/src
export TRITON_CACHE_DIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/triton-${SLURM_JOB_ID:-local}
export TORCHINDUCTOR_CACHE_DIR=${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/inductor-${SLURM_JOB_ID:-local}
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${OUTPUT}"
cd "${CODE}"
"${TIPS_FIT_PYTHON:-python}" -m tips.fit.train.benchmark \
  --config "${TIPS_CONFIG:?set TIPS_CONFIG to the experiment YAML of the run}" \
  --checkpoint "${CHECKPOINT}" --output "${OUTPUT}" \
  --max-atom-queries "${TIPS_BENCHMARK_MAX_ATOM_QUERIES:?atoms times states per call of the model}"
