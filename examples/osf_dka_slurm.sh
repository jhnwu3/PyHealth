#!/usr/bin/env bash
# Runs examples/osf_dka_prediction.py on NCSA Nightingale through Slurm, in one call.
#
# Usage (from ~/PyHealth on ng-login01 or ng-login02):
#
#   examples/osf_dka_slurm.sh [launcher options] [-- osf_dka_prediction.py options]
#
# Launcher options:
#   --gpu [PARTITION]   Run on a GPU partition (default a100x2) with one GPU.
#                       Without it, the job runs on the cpu partition.
#   --time HH:MM:SS     Wall time (default 04:00:00; Slurm's own default is 30 min).
#   --cpus N            CPU cores (default 16).
#   --interactive       Run in the foreground with srun instead of submitting
#                       with sbatch; output stays in your terminal.
#   --prepare           Pass --dexcom-dir and --glooko-root from the settings
#                       file, so the dataset links and flattens glucose data
#                       if needed.
#   --dry-run           Print the job script and stop.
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
#   # First run: rebuild everything, count windows, on CPU.
#   examples/osf_dka_slurm.sh --prepare -- --task glucose-windows --rebuild --stride-days 7
#
#   # Train StageNet on one A100 for up to 8 hours.
#   examples/osf_dka_slurm.sh --gpu --time 08:00:00 -- \
#       --task glucose-windows --model StageNet --train --epochs 10
#
# Logs go to $OSF_LOGS (protected storage), never to the repository.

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

partition=cpu gpu="" wall=04:00:00 cpus=16 interactive=0 prepare=0 dry_run=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)
            if [[ $# -gt 1 && "$2" != -* ]]; then partition="$2"; shift; else partition=a100x2; fi
            gpu=1 ;;
        --time) wall="$2"; shift ;;
        --cpus) cpus="$2"; shift ;;
        --interactive) interactive=1 ;;
        --prepare) prepare=1 ;;
        --dry-run) dry_run=1 ;;
        --) shift; break ;;
        -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
        *) echo "Unknown launcher option $1 (run options go after --)" >&2; exit 1 ;;
    esac
    shift
done

repo="$(cd "$(dirname "$0")/.." && pwd)"
run=(python examples/osf_dka_prediction.py --root "$OSF_ROOT" --cache-dir "$OSF_CACHE"
     --num-workers "$((cpus > 1 ? cpus / 2 : 1))")
if [[ $prepare -eq 1 ]]; then
    : "${OSF_DEXCOM:?set OSF_DEXCOM in $settings for --prepare}"
    : "${OSF_GLOOKO:?set OSF_GLOOKO in $settings for --prepare}"
    run+=(--dexcom-dir "$OSF_DEXCOM" --glooko-root "$OSF_GLOOKO")
fi
run+=("$@")

slurm=(--partition="$partition" --nodes=1 --ntasks=1 --cpus-per-task="$cpus" --time="$wall"
       --job-name=osf_dka)
[[ -n "$gpu" ]] && slurm+=(--gres=gpu:1)
[[ -n "${OSF_ACCOUNT:-}" ]] && slurm+=(--account="$OSF_ACCOUNT")

# The job inherits this shell's environment (PATH included); conda's hook
# makes "conda activate" work in a non-interactive job shell.
body="eval \"\$(conda shell.bash hook)\"
conda activate ${OSF_CONDA_ENV:-osf}
set -euo pipefail
cd $(printf '%q' "$repo")
echo \"Host: \$(hostname)  GPUs: \${CUDA_VISIBLE_DEVICES:-none}  Commit: \$(git rev-parse --short HEAD)\"
time $(printf '%q ' "${run[@]}")"

if [[ $dry_run -eq 1 ]]; then
    printf '#!/bin/bash\n'; printf '#SBATCH %s\n' "${slurm[@]}"
    printf '#SBATCH --output=%s/%%x_%%j.out\n' "$OSF_LOGS"; printf '%s\n' "$body"
    exit 0
fi

mkdir -p "$OSF_LOGS"
if [[ $interactive -eq 1 ]]; then
    exec srun "${slurm[@]}" --pty bash -c "$body"
fi
job=$(printf '#!/bin/bash\n%s\n' "$body" | sbatch --parsable "${slurm[@]}" \
      --output="$OSF_LOGS/%x_%j.out")
echo "Submitted job $job on $partition. Log: $OSF_LOGS/osf_dka_${job}.out"
echo "Follow it:  tail -f $OSF_LOGS/osf_dka_${job}.out     Status:  squeue -j $job"
