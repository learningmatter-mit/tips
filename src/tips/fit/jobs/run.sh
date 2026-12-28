#!/usr/bin/env bash
# Run COMMAND as a job of a fit, with the code snapshot of the build on PYTHONPATH (tips.fit.launch submits it):
#   TIPS_FIT_CODE=<snapshot> [TIPS_FIT_OMP=THREADS] bash run.sh COMMAND [ARGS ...]
set -uo pipefail
CODE=${TIPS_FIT_CODE:?TIPS_FIT_CODE: the code snapshot of the build}
export PYTHONPATH=$CODE/src PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${TIPS_FIT_OMP:-${SLURM_CPUS_PER_TASK:-8}}
umask 007
echo "[fit] $(date '+%F %T') $(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-} code=$CODE ($(cat "$CODE/COMMIT" 2>/dev/null)): $*"
if [ -n "${SLURM_JOB_GPUS:-}" ] && command -v nvidia-smi > /dev/null; then nvidia-smi -L; fi
"$@"
status=$?
echo "[fit] $(date '+%F %T') exit $status"
exit $status
