#!/usr/bin/env bash
# One line of a job list, run as array.sbatch runs it but on no card: for the jobs that need
# numpy or a tokeniser only (forecast-new.sh: choose, the frozen check, predict, the score).
#
#   sbatch [--gres=...] -o runs/logs/<name>-%j.out launch/axon/cardless.sbatch <job-list> <line>
#
# The same environment as array.sbatch: the project's .venv, .env, the Hugging Face cache read
# offline, and SLK_COMMIT (marked dirty on uncommitted changes).
#SBATCH --job-name=slk-cardless
#SBATCH --account=abbott
#SBATCH --partition=abbott
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=runs/logs/slurm-%j.out
set -uo pipefail

if [ $# -lt 2 ]; then
  echo "usage: sbatch launch/axon/cardless.sbatch <job-list> <line>" >&2
  exit 2
fi
JOBS=$1
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}" || exit 2
mkdir -p runs/logs
# shellcheck disable=SC1091
. .venv/bin/activate
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi
if [ -z "${HF_HOME:-}" ] && [ -d "$HOME/subliminal-learning/.hf_cache" ]; then
  HF_HOME=$HOME/subliminal-learning/.hf_cache
fi
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
SLK_COMMIT=$(git rev-parse --short HEAD)
git diff --quiet HEAD -- . || SLK_COMMIT="$SLK_COMMIT-dirty"
export SLK_COMMIT
LINE=$(sed -n "${2}p" "$JOBS")
case "$LINE" in
  ''|'#'*)
    echo "line $2: empty or a comment; nothing to run"
    exit 0
    ;;
esac
echo "[$(date '+%F %T')] line $2 on $(hostname), no card: $LINE"
PYTHONPATH=$PWD bash -c "$LINE"
STATUS=$?
echo "[$(date '+%F %T')] line $2 finished with status $STATUS"
exit $STATUS
