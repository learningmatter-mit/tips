#!/usr/bin/env bash
# Train one model from an experiment YAML (tips.fit.train.train_pretrained under torchrun, on one or more nodes):
#   TIPS_CONFIG=RUNS/NAME/configs/painn-m0.yaml TIPS_RUN_DIR=RUNS/NAME/base/painn/m0 TIPS_FIT_CODE=<snapshot> \
#     [TIPS_FIT_PYTHON=python] [TIPS_FIT_GPUS=1] bash train.sh
# It resumes from RUN/last when that exists.  TIPS_FIT_GPUS is the number of processes outside Slurm.
set -euo pipefail

readonly CODE=${TIPS_FIT_CODE:?TIPS_FIT_CODE: the code snapshot of the build}
readonly PY=${TIPS_FIT_PYTHON:-python}
export PYTHONPATH=${CODE}/src${PYTHONPATH:+:${PYTHONPATH}}
readonly CONFIG=${TIPS_CONFIG:?set TIPS_CONFIG to an experiment YAML}
readonly RUN_DIR=${TIPS_RUN_DIR:?set TIPS_RUN_DIR to the run directory}
readonly GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:-${TIPS_FIT_GPUS:-1}}
readonly CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8}
readonly NNODES=${SLURM_NNODES:-1}

mkdir -p "${RUN_DIR}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
for dir in "${TORCH_HOME:-}" "${XDG_CACHE_HOME:-}"; do [ -z "${dir}" ] || mkdir -p "${dir}"; done

cd "${CODE}"

resume_arguments=()
if [[ -f "${RUN_DIR}/last.safetensors" && -f "${RUN_DIR}/last.json" ]]; then
  resume_arguments=(--resume "${RUN_DIR}/last")
elif [[ -e "${RUN_DIR}/last.safetensors" || -e "${RUN_DIR}/last.json" ]]; then
  echo "Existing initial-run checkpoint is incomplete: ${RUN_DIR}/last" >&2
  exit 2
fi

train=(-m tips.fit.train.train_pretrained --config "${CONFIG}" --run-dir "${RUN_DIR}"
  --max-resample-attempts 20 "${resume_arguments[@]}")

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  exec "${PY}" -m torch.distributed.run --nnodes=1 --nproc-per-node="${GPUS_PER_NODE}" --standalone "${train[@]}"
fi

# On one node torchrun picks a free port, since a fixed one can collide on a shared node.
readonly RENDEZVOUS_HOST=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
readonly RENDEZVOUS_PORT=$((20000 + SLURM_JOB_ID % 20000))
rendezvous=(--rdzv-id="${SLURM_JOB_ID}" --rdzv-backend=c10d --rdzv-endpoint="${RENDEZVOUS_HOST}:${RENDEZVOUS_PORT}")
if [[ "${NNODES}" == 1 ]]; then
  rendezvous=(--standalone)
fi
srun \
  --nodes="${NNODES}" \
  --ntasks="${NNODES}" \
  --ntasks-per-node=1 \
  --gpus-per-task="${GPUS_PER_NODE}" \
  --cpus-per-task="${CPUS_PER_TASK}" \
  --kill-on-bad-exit=1 \
  bash -c '
    set -euo pipefail
    readonly node_tmp=${SLURM_TMPDIR:-${TMPDIR:-/tmp}/tips-fit-${SLURM_JOB_ID}-${SLURM_NODEID}}
    export TMPDIR=${node_tmp}
    export TORCHINDUCTOR_CACHE_DIR=${node_tmp}/torchinductor
    export TRITON_CACHE_DIR=${node_tmp}/triton
    mkdir -p "${TMPDIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}"
    exec "$@"
  ' bash \
  "${PY}" -m torch.distributed.run \
    --nnodes="${NNODES}" \
    --nproc-per-node="${GPUS_PER_NODE}" \
    "${rendezvous[@]}" \
    "${train[@]}"
