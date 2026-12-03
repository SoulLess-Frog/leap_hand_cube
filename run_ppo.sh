#!/bin/bash
#SBATCH --job-name=leap_ppo
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=ppo_%j.log
#
# Launch PPO (or SAC, see below) training on the cluster, avoiding GPUs that are already busy.
#
#   ./run_ppo.sh --note "what I'm trying"     (from the project folder, on the login node)
#   sbatch run_ppo.sh --note "..."            (also works; skips step 1)
#
# Any arguments are passed on to the trainer: train_ppo.py, or train_sac.py via
#   ./run_sac.sh --note "..."          (same as TRAIN_SCRIPT=train_sac.py ./run_ppo.sh ...)
# The Slurm job is named leap_<algo> and logs to <algo>_<jobid>.log.
#
# Partition: ws-ia by default (workstations with 1 GPU each; per user: 2 jobs, 24 CPUs,
# 110 GB, so PPO and SAC can run at the same time on separate GPUs). The 'gpu' partition
# (gpu-01..04, 8 GPUs each) allows only 1 GPU per user: PARTITION=gpu ./run_ppo.sh ...
#
# 1. On the login node: picks the node with the most GPUs that Slurm has not handed out
#    yet, and submits this script there.
# 2. Inside the job: checks that the GPU Slurm gave us is really idle. Other people
#    sometimes run on GPUs outside Slurm, which makes the sim ~10x slower. If it is
#    busy, the job resubmits itself excluding this node and exits (up to MAX_TRIES),
#    deleting its own log; the job that trains prints that history at the top of its log.
# Logs: the training job's log is moved into its run folder (runs/<algo>_<time>/) once the
#    trainer has created it, so nothing is left in the project root.
#    Only the GPU Slurm allocated is ever used.

set -uo pipefail

PARTITION="${PARTITION:-ws-ia}"
export PARTITION
TIME_LIMIT="${TIME_LIMIT:-08:00:00}"  # e.g. TIME_LIMIT=20:00:00 ./run_ppo.sh ... (ws-ia allows up to 1 day)
export TIME_LIMIT
MAX_TRIES=3       # resubmissions before giving up and training on whatever GPU we got
MAX_UTIL=10       # % average utilisation above which the GPU counts as busy
MAX_MEM_MB=1000   # MiB already in use above which the GPU counts as busy

TRAIN_SCRIPT="${TRAIN_SCRIPT:-train_ppo.py}"
ALGO="${TRAIN_SCRIPT#train_}"; ALGO="${ALGO%.py}"   # ppo / sac
export TRAIN_SCRIPT

# carried over to resubmitted jobs through the environment (--export=ALL); not on the
# --export line itself, because sbatch splits that on commas (breaks "gpu-03,gpu-04")
export PPO_EXCLUDE="${PPO_EXCLUDE:-}" PPO_TRIES="${PPO_TRIES:-0}" PPO_HISTORY="${PPO_HISTORY:-}"
EXCLUDE="$PPO_EXCLUDE"
TRIES="$PPO_TRIES"

submit() {  # submit() <extra sbatch args...> -- <train args...>
    local opts=()
    while [[ $# -gt 0 && $1 != "--" ]]; do opts+=("$1"); shift; done
    shift
    sbatch --chdir="$PROJECT" --partition="$PARTITION" --time="$TIME_LIMIT" --job-name="leap_$ALGO" --output="${ALGO}_%j.log" \
        --export=ALL \
        "${opts[@]}" "$PROJECT/run_ppo.sh" "$@"
}

best_node() {  # node with the most Slurm-free GPUs, skipping excluded nodes
    sinfo -p "$PARTITION" -N -h -O "NodeList:30,StateLong:20,Gres:60,GresUsed:80" |
    awk -v ex=",$EXCLUDE," '
        $2 ~ /^(idle|mixed)/ && index(ex, "," $1 ",") == 0 {
            split($3, t, ":"); total = t[length(t)] + 0
            g = $4; sub(/\(.*/, "", g)   # drop "(IDX:...)"
            split(g, u, ":"); used = u[length(u)] + 0
            if (total - used > best) { best = total - used; node = $1 }
        }
        END { if (node != "") print node, best }'
}

# ---- 1. not inside a job yet: choose a node and submit --------------------------------
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    PROJECT="$(cd "$(dirname "$0")" && pwd)"
    read -r node free < <(best_node)
    if [[ -n "${node:-}" ]] && (( free > 1 )); then
        echo "submitting to $node ($free GPUs free according to Slurm)"
        submit --nodelist="$node" -- "$@"
    elif [[ -n "${node:-}" ]]; then  # single-GPU nodes (ws-ia): let Slurm pick, so two jobs don't queue on one node
        echo "submitting to $PARTITION (Slurm picks a node with a free GPU)"
        submit -- "$@"
    else
        echo "no node with a free GPU right now; submitting to the queue"
        submit -- "$@"
    fi
    exit $?
fi

# ---- 2. inside the job: make sure our GPU is not shared --------------------------------
PROJECT="${SLURM_SUBMIT_DIR:?}"
cd "$PROJECT" || exit 1
[[ -f "src/leap_hand_cube/$TRAIN_SCRIPT" ]] || { echo "run this from the project folder ($PROJECT)"; exit 1; }

GPU="${CUDA_VISIBLE_DEVICES%%,*}"
NODE="${SLURMD_NODENAME:-$(hostname -s)}"
util_sum=0
for _ in 1 2 3 4 5; do
    u=$(nvidia-smi -i "$GPU" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
    util_sum=$((util_sum + u))
    sleep 1
done
util=$((util_sum / 5))
mem=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
procs=$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)
export TRAIN_LOG="$PROJECT/${ALGO}_${SLURM_JOB_ID}.log"  # moved into the run folder by the trainer
[[ -n "$PPO_HISTORY" ]] && echo "earlier attempts:${PPO_HISTORY}"
echo "node $NODE  GPU $GPU  utilisation ${util}%  memory used ${mem} MiB"
[[ -n "$procs" ]] && echo "other processes on this GPU:" && echo "$procs"

if (( util > MAX_UTIL || mem > MAX_MEM_MB )); then
    if (( TRIES < MAX_TRIES )); then
        EXCLUDE="${EXCLUDE:+$EXCLUDE,}$NODE"
        TRIES=$((TRIES + 1))
        export PPO_EXCLUDE="$EXCLUDE" PPO_TRIES="$TRIES"
        export PPO_HISTORY="${PPO_HISTORY}
  job $SLURM_JOB_ID: $NODE GPU $GPU busy (${util}% util, ${mem} MiB used${procs:+ by: ${procs//$'\n'/; }})"
        node=""; read -r node free < <(best_node)
        if [[ -n "${node:-}" ]]; then
            echo "GPU is busy -> resubmitting without node(s) $EXCLUDE (try $TRIES/$MAX_TRIES)"
            if (( free > 1 )); then
                submit --exclude="$EXCLUDE" --nodelist="$node" -- "$@"
            else
                submit --exclude="$EXCLUDE" -- "$@"
            fi
            rm -f "$TRAIN_LOG"  # nothing trained here; the next job prints this attempt in its log
            exit 0
        fi
        # no other usable node: an --exclude covering them all would pend forever
        echo "WARN: GPU is busy and no other node has a free GPU; training here anyway (expect it to be slow)."
    else
        echo "WARN: GPU is busy but $MAX_TRIES resubmissions were already tried; training here anyway (expect it to be slow)."
    fi
fi

# uv lives in the micromamba 'tools' env, which non-interactive shells (ssh, sbatch) don't activate
command -v uv >/dev/null || export PATH="$HOME/micromamba/envs/tools/bin:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
command -v uv >/dev/null || { echo "ERROR: uv not found on PATH"; exit 1; }

export PYOPENGL_PLATFORM=egl  # headless rendering for the training videos
export PYTHONUNBUFFERED=1     # logs update live (stdout to a file is block-buffered otherwise)
exec uv run --no-sync python "./src/leap_hand_cube/$TRAIN_SCRIPT" "$@"
