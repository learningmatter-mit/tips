#!/usr/bin/env bash
# Evaluate one checkpoint on a split (tips.fit.train.evaluate_pretrained under torchrun):
#   TIPS_CONFIG=RUNS/NAME/configs/esen-m0-eval.yaml TIPS_CHECKPOINT=RUN/last [TIPS_EVAL_SPLIT=test] \
#     [TIPS_EVAL_OUTPUT_DIR=RUN/evaluation/test] TIPS_FIT_CODE=<snapshot> bash evaluate.sh
set -euo pipefail

readonly CODE=${TIPS_FIT_CODE:?TIPS_FIT_CODE: the code snapshot of the build}
readonly PY=${TIPS_FIT_PYTHON:-python}
export PYTHONPATH=${CODE}/src${PYTHONPATH:+:${PYTHONPATH}}
readonly CONFIG=${TIPS_CONFIG:?set TIPS_CONFIG to an experiment YAML (e.g. RUNS/NAME/configs/esen-m0-eval.yaml, written by tips.fit.base)}
readonly GPUS_PER_NODE=${SLURM_GPUS_ON_NODE:-${TIPS_FIT_GPUS:-1}}
readonly CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8}
readonly NNODES=${SLURM_NNODES:-1}
readonly CHECKPOINT=${TIPS_CHECKPOINT:?set TIPS_CHECKPOINT to a checkpoint (e.g. RUN/last)}
readonly OUTPUT_DIR=${TIPS_EVAL_OUTPUT_DIR:-$(dirname -- "${CHECKPOINT}")/evaluation/test}

checkpoint_base=$(realpath -m -- "${CHECKPOINT}")
output_dir=$(realpath -m -- "${OUTPUT_DIR}")
readonly final_model=$(dirname -- "${checkpoint_base}")/model.safetensors
if [[ ! -f "${checkpoint_base}.safetensors" || ! -f "${checkpoint_base}.json" ]]; then
  echo "Checkpoint is incomplete: ${checkpoint_base}" >&2
  exit 2
fi
if [[ ! -f "${final_model}" ]]; then
  echo "Training is not complete, no ${final_model}" >&2
  exit 2
fi
mkdir -p "${output_dir}"
for dir in "${TORCH_HOME:-}" "${XDG_CACHE_HOME:-}"; do [ -z "${dir}" ] || mkdir -p "${dir}"; done

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
cd "${CODE}"

evaluate=(-m tips.fit.train.evaluate_pretrained --config "${CONFIG}" --checkpoint "${checkpoint_base}"
  --output-dir "${output_dir}" --split "${TIPS_EVAL_SPLIT:-test}")

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  exec "${PY}" -m torch.distributed.run --nnodes=1 --nproc-per-node="${GPUS_PER_NODE}" --standalone "${evaluate[@]}"
fi

# On one node torchrun picks a free port, since a fixed one can collide on a shared node.
readonly RENDEZVOUS_HOST=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
readonly RENDEZVOUS_PORT=$((21000 + SLURM_JOB_ID % 20000))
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
    "${evaluate[@]}"
