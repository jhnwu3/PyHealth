#!/usr/bin/env bash
# Runs examples/osf_dka_prediction.py on NCSA Nightingale through Slurm, in one call.
#
# Usage (from ~/PyHealth on ng-login01 or ng-login02):
#
#   examples/osf_dka_slurm.sh [launcher options] [-- osf_dka_prediction.py options]
#
# Launcher options:
#   --pipeline          Submit two jobs: first, preparation and every cache on a
#                       whole CPU node (runs with --count-only); then, once it
#                       succeeds, the run itself on a GPU. Implies --prepare
#                       for the CPU job. GPU options below apply to the second.
#   --gpu [PARTITION]   Run on a GPU partition (default a100x2) with one GPU.
#                       Without it, the job runs on the cpu partition.
#   --time HH:MM:SS     Wall time (default 04:00:00; Slurm's own default is 30 min).
#   --cpus N            CPU cores (default 16; 64 for the --pipeline CPU job).
#   --mem SIZE          Memory, e.g. 200G (default: Slurm's default for the partition).
#   --after JOBID       Start only after job JOBID finishes successfully.
#   --interactive       Run in the foreground with srun instead of sbatch.
#   --prepare           Pass --dexcom-dir and --glooko-root from the settings
#                       file, so the dataset links and flattens glucose data
#                       if needed.
#   --dry-run           Print the job script(s) and stop.
#
# Settings come from ~/.osf_dka.env (or the file in $OSF_DKA_ENV), a list of
# shell variable assignments, so no cluster paths live in this repository:
#
#   OSF_ROOT=/projects/<group>/RITM0187468_DKA_CSV
#   OSF_CACHE=/projects/<group>/pyhealth_cache
#   OSF_LOGS=/projects/<group>/pyhealth_logs
#   OSF_DEXCOM=/projects/<group>/unscrubbed_dexom     # for --prepare
#   OSF_GLOOKO=/projects/<group>/Glooko               # for --prepare
#   OSF_CONDA_ENV=osf                                 # optional
#   OSF_ACCOUNT=<slurm account>                       # optional
#
# Examples:
#
#   # Prepare on a CPU node, then train StageNet on an A100:
#   examples/osf_dka_slurm.sh --pipeline --gpu --time 08:00:00 -- \
#       --task glucose-windows --model StageNet --train --epochs 10 --rebuild
#
#   # Just count windows on CPU:
#   examples/osf_dka_slurm.sh --prepare -- --task glucose-windows --stride-days 7
#
# Logs go to $OSF_LOGS (protected storage). The job log holds only counts,
# metrics, timings and error types; full tracebacks, which can quote data,
# are written beside it as traceback_<jobid>_<stage>.txt.

set -euo pipefail

settings="${OSF_DKA_ENV:-$HOME/.osf_dka.env}"
if [[ ! -f "$settings" ]]; then
    echo "No settings file at $settings. Create it with OSF_ROOT, OSF_CACHE and OSF_LOGS;" >&2
    echo "see the top of $0." >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$settings"
: "${OSF_ROOT:?set OSF_ROOT in $settings}"
: "${OSF_CACHE:?set OSF_CACHE in $settings}"
: "${OSF_LOGS:?set OSF_LOGS in $settings}"

partition=cpu gpu="" wall=04:00:00 cpus="" mem="" after="" interactive=0 prepare=0
dry_run=0 pipeline=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --pipeline) pipeline=1 ;;
        --gpu)
            if [[ $# -gt 1 && "$2" != -* ]]; then partition="$2"; shift; else partition=a100x2; fi
            gpu=1 ;;
        --time) wall="$2"; shift ;;
        --cpus) cpus="$2"; shift ;;
        --mem) mem="$2"; shift ;;
        --after) after="$2"; shift ;;
        --interactive) interactive=1 ;;
        --prepare) prepare=1 ;;
        --dry-run) dry_run=1 ;;
        --) shift; break ;;
        -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
        *) echo "Unknown launcher option $1 (run options go after --)" >&2; exit 1 ;;
    esac
    shift
done
run_args=("$@")
repo="$(cd "$(dirname "$0")/.." && pwd)"

# Prints a job script: a header that records where and how it ran, the run,
# and a footer that explains the exit code.
job_script() {  # job_script <cpus> <prepare 0|1> <run args...>
    local n="$1" with_prepare="$2"; shift 2
    local run=(python examples/osf_dka_prediction.py --root "$OSF_ROOT" --cache-dir "$OSF_CACHE"
               --log-dir "$OSF_LOGS" --num-workers "$((n > 2 ? n / 2 : 1))"
               --prepare-workers "$((n > 1 ? n - 1 : 1))")
    if [[ "$with_prepare" -eq 1 ]]; then
        : "${OSF_DEXCOM:?set OSF_DEXCOM in $settings to prepare}"
        : "${OSF_GLOOKO:?set OSF_GLOOKO in $settings to prepare}"
        run+=(--dexcom-dir "$OSF_DEXCOM" --glooko-root "$OSF_GLOOKO")
    fi
    run+=("$@")
    cat <<EOF
#!/bin/bash
# The job inherits the submitting shell's environment (PATH included); conda's
# hook makes "conda activate" work in a non-interactive job shell.
eval "\$(conda shell.bash hook)"
conda activate ${OSF_CONDA_ENV:-osf}
cd $(printf '%q' "$repo")
echo "== job \${SLURM_JOB_ID:-local} on \$(hostname), partition \${SLURM_JOB_PARTITION:-none}, \$(date)"
echo "== cpus \${SLURM_CPUS_PER_TASK:-?}, memory \${SLURM_MEM_PER_NODE:-default} MB, code \$(git rev-parse --short HEAD)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/== gpu /'
echo "== python \$(command -v python)"
start=\$(date +%s)
set +e
$(printf '%q ' "${run[@]}")
code=\$?
set -e
echo "== exit code \$code after \$(( (\$(date +%s) - start) / 60 )) min"
case \$code in
    0) echo "== finished OK" ;;
    10|11|12|13|14|15) echo "== failed in a Python stage (10 setup, 11 dataset, 12 task, 13 model, 14 train, 15 evaluate); see FAILED above" ;;
    137) echo "== killed (SIGKILL): most often out of memory. Retry with --mem (e.g. --mem 200G) or fewer workers. Check: sacct -j \${SLURM_JOB_ID:-} -o JobID,State,MaxRSS,ReqMem" ;;
    143|140) echo "== terminated (SIGTERM): usually the time limit. Retry with a longer --time; the thread dump above shows where it was" ;;
    139) echo "== segmentation fault in native code (torch/polars); the faulthandler dump above shows the Python location" ;;
    *) echo "== failed; see the messages above. Check: sacct -j \${SLURM_JOB_ID:-} -o JobID,State,ExitCode,MaxRSS,Elapsed" ;;
esac
exit \$code
EOF
}

slurm_options() {  # slurm_options <partition> <gpu 0|1> <cpus> <dependency>
    local opts=(--partition="$1" --nodes=1 --ntasks=1 --cpus-per-task="$3" --time="$wall"
                --job-name=osf_dka)
    [[ "$2" -eq 1 ]] && opts+=(--gres=gpu:1)
    [[ -n "$mem" ]] && opts+=(--mem="$mem")
    [[ -n "$4" ]] && opts+=(--dependency=afterok:"$4" --kill-on-invalid-dep=yes)
    [[ -n "${OSF_ACCOUNT:-}" ]] && opts+=(--account="$OSF_ACCOUNT")
    printf '%s\n' "${opts[@]}"
}

submit() {  # submit <partition> <gpu 0|1> <cpus> <dependency> <prepare> <run args...>
    local part="$1" use_gpu="$2" n="$3" dep="$4" with_prepare="$5"; shift 5
    local opts=()
    while IFS= read -r line; do opts+=("$line"); done < <(slurm_options "$part" "$use_gpu" "$n" "$dep")
    local script
    script="$(job_script "$n" "$with_prepare" "$@")"
    if [[ $dry_run -eq 1 ]]; then
        echo "---- job on $part ----" >&2
        printf '#SBATCH %s\n' "${opts[@]}" "--output=$OSF_LOGS/%x_%j.out" >&2
        printf '%s\n' "$script" >&2
        echo "DRYRUN"
        return
    fi
    # Submit a file, not stdin: Nightingale's sbatch is a wrapper that doesn't
    # pass a piped script through ("Batch script is empty!"). The file also
    # records exactly what ran.
    mkdir -p "$OSF_LOGS/jobs"
    local file
    file="$(mktemp "$OSF_LOGS/jobs/osf_dka_$(date +%Y%m%d-%H%M%S)_XXXXXX")"
    printf '%s\n' "$script" > "$file"
    chmod 640 "$file"
    local out
    out="$(sbatch --parsable "${opts[@]}" --output="$OSF_LOGS/%x_%j.out" "$file")"
    # The wrapper may print notices; the job id is the last line (id[;cluster]).
    out="$(printf '%s\n' "$out" | tail -n 1)"
    out="${out%%;*}"
    if [[ ! "$out" =~ ^[0-9]+$ ]]; then
        echo "sbatch did not return a job id (got: $out); script kept at $file" >&2
        return 1
    fi
    echo "$out"
}

gpu_flag=0; [[ -n "$gpu" ]] && gpu_flag=1

if [[ $pipeline -eq 1 ]]; then
    # CPU job: preparation, event cache and task cache, no training.
    cpu_job=$(submit cpu 0 "${cpus:-64}" "$after" 1 "${run_args[@]}" --count-only | tail -n 1)
    # GPU job: same options, so it reuses those caches; no rebuild, no preparation.
    gpu_args=()
    for a in "${run_args[@]}"; do [[ "$a" == "--rebuild" ]] || gpu_args+=("$a"); done
    [[ $gpu_flag -eq 1 ]] || partition=a100x2
    dep="$cpu_job"; [[ $dry_run -eq 1 ]] && dep="CPUJOB"
    if ! gpu_job=$(submit "$partition" 1 16 "$dep" 0 "${gpu_args[@]}" | tail -n 1); then
        if [[ $dry_run -eq 0 ]]; then
            echo "GPU job submission failed; cancelling CPU job $cpu_job" >&2
            scancel "$cpu_job" || true
        fi
        exit 1
    fi
    [[ $dry_run -eq 1 ]] && exit 0
    echo "Submitted CPU job $cpu_job (prepare + caches), then GPU job $gpu_job on $partition after it succeeds."
    echo "Logs:    $OSF_LOGS/osf_dka_${cpu_job}.out  and  $OSF_LOGS/osf_dka_${gpu_job}.out"
    echo "Status:  squeue -u \$USER    (the GPU job waits with reason 'Dependency')"
    echo "If the CPU job fails, the GPU job is cancelled automatically."
    exit 0
fi

n="${cpus:-16}"
if [[ $interactive -eq 1 ]]; then
    opts=()
    while IFS= read -r line; do opts+=("$line"); done < <(slurm_options "$partition" "$gpu_flag" "$n" "$after")
    mkdir -p "$OSF_LOGS"
    exec srun "${opts[@]}" --pty bash -c "$(job_script "$n" "$prepare" "${run_args[@]}")"
fi
job=$(submit "$partition" "$gpu_flag" "$n" "$after" "$prepare" "${run_args[@]}" | tail -n 1)
[[ $dry_run -eq 1 ]] && exit 0
echo "Submitted job $job on $partition. Log: $OSF_LOGS/osf_dka_${job}.out"
echo "Follow it:  tail -f $OSF_LOGS/osf_dka_${job}.out     Status:  squeue -j $job"
