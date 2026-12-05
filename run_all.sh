#!/usr/bin/env bash
# ======================================================================================================================
#  gc-ids, revision round 2 - ONE command for everything:
#      bash run_all.sh                      # setup -> data -> tests -> smoke -> all experiments -> analysis -> zip
#  Re-running the same command RESUMES (finished steps and runs are skipped). Other commands:
#      bash run_all.sh status               # progress, GPUs, running chunks
#      bash run_all.sh stop                 # clean stop after the current variant (give the GPU back); resume later
#      bash run_all.sh report               # analysis + results zip now (also while experiments run)
#      bash run_all.sh add-gpu 1            # also use GPU 1 (e.g. when the colleague has finished)
#      bash run_all.sh kill                 # emergency stop (at most the variant in progress is lost)
#      bash run_all.sh download             # only download + verify the datasets (needs a Kaggle API token for
#                                           # UNSW-NB15 and CIC-IDS2017: ~/.kaggle/kaggle.json)
#  Options (or environment variables):
#      --data DIR       folder with the downloaded datasets, searched recursively   (DATA_SRC, default ~/datasets)
#      --gpus "0 1"     GPUs to use; "auto" = every GPU with < 2 GB used and < 30 % load   (GPUS, default auto)
#      --per-gpu N      workers per GPU                                                (PER_GPU, default 3)
#      --groups "..."   only these plan groups, e.g. "e3_scarce e1_ddpm"               (RUN_GROUPS, default all)
#      --no-tmux        run in the foreground (by default the run is started inside tmux session "gcids")
#      --report-hours H write analysis + zip every H hours while running              (REPORT_HOURS, default 6)
# ======================================================================================================================
set -o pipefail
cd "$(dirname "$(readlink -f "$0")")"
HERE=$(pwd)
PLAN=${GCIDS_PLAN:-plans/round2_4090.yaml}          # test hooks: GCIDS_PLAN, GCIDS_NO_ENV, GCIDS_ALLOW_CPU, GCIDS_LAX
ROOT=runs/$(basename "$PLAN" .yaml)
SESSION=gcids

CMD=all
case "${1:-}" in
  all|status|stop|report|add-gpu|kill|smoke|data|download) CMD=$1; shift ;;
esac
DATA_SRC=${DATA_SRC:-$HOME/datasets}; GPUS=${GPUS:-auto}; PER_GPU=${PER_GPU:-3}; RUN_GROUPS=${RUN_GROUPS:-}
REPORT_HOURS=${REPORT_HOURS:-6}; NO_TMUX=${NO_TMUX:-}; EXTRA_GPU=""
ARGS=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --data) DATA_SRC=$2; shift 2 ;;
    --gpus) GPUS=$2; shift 2 ;;
    --per-gpu) PER_GPU=$2; shift 2 ;;
    --groups) RUN_GROUPS=$2; shift 2 ;;
    --report-hours) REPORT_HOURS=$2; shift 2 ;;
    --no-tmux) NO_TMUX=1; shift ;;
    [0-9]*) EXTRA_GPU=$1; shift ;;
    *) echo "unknown option $1 (see the header of run_all.sh)"; exit 2 ;;
  esac
done
mkdir -p runs "$ROOT/logs"

say()  { echo -e "\n\033[1;34m[$(date '+%F %T')] $*\033[0m"; }
fail() { echo -e "\n\033[1;31m[$(date '+%F %T')] ERROR: $*\033[0m"; exit 1; }

activate_env() {
  [ -n "${GCIDS_NO_ENV:-}" ] && return 0                     # use the Python environment that is already active
  if command -v conda >/dev/null 2>&1 && conda env list 2>/dev/null | grep -q "^gcids "; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate gcids; return 0
  fi
  if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate; return 0
  fi
  return 1
}

pick_gpus() {
  if [ "$GPUS" != "auto" ]; then echo "$GPUS"; return; fi
  command -v nvidia-smi >/dev/null 2>&1 || { [ -n "${GCIDS_ALLOW_CPU:-}" ] && echo 0; return; }
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' '$2 < 2000 && $3 < 30 {printf "%s ", $1}'
}

report_now() {
  say "analysis (PREREG.md) on all results so far"
  python analysis/calc_round2.py --archive results_archive --runs "$ROOT" --out "$ROOT/analysis" || echo "analysis failed (see above)"
  cp -f runs/data_check.txt "$ROOT/logs/" 2>/dev/null; cp -f runs/run_all.log "$ROOT/logs/" 2>/dev/null
  python -m gcids.queue status --plan "$PLAN" > "$ROOT/analysis/status.txt" 2>&1
  nvidia-smi > "$ROOT/logs/nvidia-smi.txt" 2>&1
  local z; z=$(python -m gcids.queue pack --plan "$PLAN" | tail -1)
  # keep the 3 newest zips
  ls -1t "${ROOT}"_results_*.zip 2>/dev/null | tail -n +4 | xargs -r rm -f
  say "results zip: $HERE/$z   (send this file)"
  echo "  report: $HERE/$ROOT/analysis/report_round2.md"
}

# ------------------------------------------------------------------ small commands
case "$CMD" in
  stop)   touch "$ROOT/STOP"; echo "STOP requested: workers finish their current variant and exit (minutes)."
          echo "Resume later with: bash run_all.sh"; exit 0 ;;
  kill)   pkill -f "gcids.queue" ; pkill -f "gcids.run" ; echo "killed. Resume with: bash run_all.sh"; exit 0 ;;
  status) activate_env || true
          python -m gcids.queue status --plan "$PLAN"
          echo; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv 2>/dev/null
          echo; for f in "$ROOT"/logs/w*.log; do [ -f "$f" ] && { echo "== $(basename "$f")"; tail -n 2 "$f"; }; done
          tmux has-session -t $SESSION 2>/dev/null && echo -e "\ntmux session '$SESSION' is running: tmux attach -t $SESSION"
          exit 0 ;;
  report) activate_env || fail "environment not set up yet: run  bash run_all.sh  first"
          report_now; exit 0 ;;
  add-gpu)
          activate_env || fail "environment not set up yet"
          [ -n "$EXTRA_GPU" ] || fail "usage: bash run_all.sh add-gpu <gpu index>"
          c="cd $HERE && source run_all_env.sh && python -m gcids.queue run --plan $PLAN --gpus $EXTRA_GPU --per-gpu $PER_GPU ${RUN_GROUPS:+--groups $RUN_GROUPS}"
          if tmux has-session -t $SESSION 2>/dev/null; then
            tmux new-window -t $SESSION -n "gpu$EXTRA_GPU" "bash -c '$c; read'"
            echo "workers for GPU $EXTRA_GPU started in tmux window gpu$EXTRA_GPU (session $SESSION)"
          else
            nohup bash -c "$c" >> "$ROOT/logs/add_gpu$EXTRA_GPU.log" 2>&1 &
            echo "workers for GPU $EXTRA_GPU started in the background (log: $ROOT/logs/add_gpu$EXTRA_GPU.log)"
          fi
          exit 0 ;;
esac

# ------------------------------------------------------------------ "all": start inside tmux so it survives logout
if [ "$CMD" = all ] && [ -z "${TMUX:-}" ] && [ -z "${GCIDS_INNER:-}" ] && [ -z "$NO_TMUX" ] && command -v tmux >/dev/null 2>&1; then
  if tmux has-session -t $SESSION 2>/dev/null; then
    echo "run_all is already running in tmux session '$SESSION'.  Watch it: tmux attach -t $SESSION   Progress: bash run_all.sh status"
    exit 0
  fi
  q=$(printf ' %q' "${ARGS[@]}")
  tmux new-session -d -s $SESSION -c "$HERE" \
    "env GCIDS_INNER=1 DATA_SRC=$(printf %q "$DATA_SRC") GPUS=$(printf %q "$GPUS") PER_GPU=$PER_GPU RUN_GROUPS=$(printf %q "$RUN_GROUPS") REPORT_HOURS=$REPORT_HOURS bash run_all.sh all$q; echo; echo '--- run_all finished: press Enter to close ---'; read"
  echo "Started in tmux session '$SESSION'."
  echo "  watch:     tmux attach -t $SESSION      (leave it running: Ctrl-b then d)"
  echo "  progress:  bash run_all.sh status"
  echo "  stop:      bash run_all.sh stop          (resume later with: bash run_all.sh)"
  exit 0
fi
exec > >(tee -a runs/run_all.log) 2>&1
say "run_all.sh $CMD  (host $(hostname), data $DATA_SRC, gpus $GPUS x $PER_GPU, groups ${RUN_GROUPS:-all})"

if [ ! -f "$HOME/.kaggle/kaggle.json" ] && [ -z "${KAGGLE_KEY:-}${KAGGLE_API_TOKEN:-}" ]; then
  echo "NOTE: no Kaggle API token (~/.kaggle/kaggle.json): UNSW-NB15 and CIC-IDS2017 cannot be downloaded automatically"
  echo "      unless they are already in $DATA_SRC. Token: kaggle.com -> Settings -> API -> Create New Token."
fi
# ------------------------------------------------------------------ 1. environment (once)
if [ ! -f runs/.setup_done ] || ! activate_env; then
  say "1/6 environment setup (one time, ~5-10 min)"
  bash scripts/setup_4090.sh || fail "environment setup failed (output above)"
  activate_env || fail "could not activate the environment"
  touch runs/.setup_done
else
  say "1/6 environment: ok ($(python -c 'import torch;print("torch",torch.__version__,"GPUs",torch.cuda.device_count())'))"
fi
# the environment for helper windows (add-gpu)
{ echo "cd $HERE"; declare -f activate_env; echo "activate_env"; } > run_all_env.sh
[ -n "${GCIDS_ALLOW_CPU:-}" ] || python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || fail "PyTorch sees no GPU (nvidia-smi ok?)"

# ------------------------------------------------------------------ 2. data
say "2/6 data: download (if missing) into $DATA_SRC, link and check every dataset"
python scripts/download_data.py --dir "$DATA_SRC" || echo "(some downloads failed - see above)"
[ "$CMD" = download ] && exit 0
python scripts/link_kaggle_data.py --input "$DATA_SRC" --data data
if ! python -m gcids.prepare_data --data data --out runs/data_check.txt ${GCIDS_LAX:+--lax}; then
  echo
  echo "KHONG CO DU LIEU BAT BUOC trong: $DATA_SRC  (tai tu dong that bai hoac chua co token Kaggle)"
  echo "UNSW-NB15 (va CIC-IDS2017) duoc tai tu Kaggle: can token API Kaggle:"
  echo "   kaggle.com -> Settings -> API -> Create New Token -> chep kaggle.json vao ~/.kaggle/kaggle.json ; chmod 600 ~/.kaggle/kaggle.json"
  echo "   roi chay lai: bash run_all.sh"
  echo "Hoac tu chep file vao $DATA_SRC (thu muc con nao cung duoc, file .zip cung duoc):"
  echo "Can co 4 file (ten dung chinh xac, hoa/thuong khong quan trong):"
  echo "   KDDTrain+.txt   KDDTest+.txt                                   (NSL-KDD)"
  echo "   UNSW_NB15_training-set.csv   UNSW_NB15_testing-set.csv       (UNSW-NB15)"
  echo "Tim xem chung dang o dau tren may:"
  echo "   find / -iname 'KDDTrain+*' -o -iname 'UNSW_NB15_t*' 2>/dev/null"
  echo "roi chay lai voi thu muc do:   bash run_all.sh --data /thu/muc/chua/du/lieu"
  fail "NSL-KDD and UNSW-NB15 are required (details in runs/data_check.txt)"
fi
[ "$CMD" = data ] && exit 0

# ------------------------------------------------------------------ 3. unit tests (once)
if [ ! -f runs/.tests_done ]; then
  say "3/6 unit tests (~2-3 min)"
  python -m pytest -q tests 2>&1 | tail -3
  [ "${PIPESTATUS[0]}" = 0 ] || fail "unit tests failed: send me runs/run_all.log"
  touch runs/.tests_done
else
  say "3/6 unit tests: passed earlier"
fi

# ------------------------------------------------------------------ 4. smoke test of the whole queue (once)
if [ ! -f runs/.smoke_done ] || [ "$CMD" = smoke ]; then
  say "4/6 smoke test: the whole queue on synthetic data (~5 min)"
  rm -rf runs/smoke
  sg=$(pick_gpus | awk '{print $1}'); sg=${sg:-0}
  python -m gcids.queue run --plan plans/smoke.yaml --gpus "$sg" --per-gpu 2 > runs/smoke.log 2>&1
  python -m gcids.queue check --plan plans/smoke.yaml || { tail -40 runs/smoke/logs/*.log; fail "smoke test incomplete: send me runs/run_all.log and runs/smoke/logs/"; }
  touch runs/.smoke_done
  [ "$CMD" = smoke ] && exit 0
else
  say "4/6 smoke test: passed earlier"
fi

# ------------------------------------------------------------------ 5. experiments
G=$(pick_gpus)
while [ -z "$G" ]; do
  say "no free GPU right now (all busy); checking again in 5 min. Force one with: bash run_all.sh --gpus 0"
  sleep 300; G=$(pick_gpus)
done
say "5/6 experiments on GPU(s) [$G] x $PER_GPU workers  (plan $PLAN; progress: bash run_all.sh status)"
python -m gcids.queue status --plan "$PLAN"
rm -f "$ROOT/STOP"
if [ "$REPORT_HOURS" != 0 ]; then
  ( while sleep $(( REPORT_HOURS * 3600 )); do report_now > "$ROOT/logs/periodic_report.log" 2>&1; done ) &
  REPORTER=$!
fi
# shellcheck disable=SC2086
python -m gcids.queue run --plan "$PLAN" --gpus $G --per-gpu "$PER_GPU" ${RUN_GROUPS:+--groups $RUN_GROUPS}
[ -n "${REPORTER:-}" ] && kill "$REPORTER" 2>/dev/null

# ------------------------------------------------------------------ 6. analysis + zip
say "6/6 analysis and results zip"
report_now
if [ -f "$ROOT/STOP" ]; then
  say "stopped on request. Resume with:  bash run_all.sh"
elif python -m gcids.queue check --plan "$PLAN"; then
  say "ALL EXPERIMENTS DONE. Send the zip above."
else
  say "queue finished but some runs are missing or were given up (see 'bash run_all.sh status' and $ROOT/logs/)."
  echo "  retry given-up chunks: python -m gcids.queue run --plan $PLAN --gpus $G --per-gpu $PER_GPU --retry-failed"
  echo "  (if CIC-IDS2017 was added later, just run: bash run_all.sh)"
fi
