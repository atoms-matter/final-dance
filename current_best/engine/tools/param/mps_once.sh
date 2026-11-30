# Sourced by jobs that call full_v_eval.sbatch several times: start MPS once for the whole job (A3), quit it at job end.
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_$SLURM_JOB_ID/log MPS_OUTER=1
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
if [ "${MPS:-1}" = 1 ] && nvidia-cuda-mps-control -d; then echo "MPS on (once for the job)"; else echo "MPS off"; unset CUDA_MPS_PIPE_DIRECTORY; fi
trap 'echo quit | nvidia-cuda-mps-control 2>/dev/null || true' EXIT
