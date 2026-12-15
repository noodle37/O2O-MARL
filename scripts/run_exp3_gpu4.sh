#!/usr/bin/env bash
# Experiment 3 on GPU 4, three trainings at a time.
#
# Waits for the experiment 2 queue to finish, then runs the groups in waves of
# three concurrent trainings.  The budget is cut to 1,000,000 env steps with an
# evaluation every 20,000 steps, which is enough to see whether the pairing
# exploration changes the learning curve.
#
#   pairing      the two agents execute a cell of the pairing the rule predicted
#   shuffle      same agents and candidate actions, the other diagonal
#   base         existing independent epsilon/N exploration (also the
#                "real teacher" group of the KL attribution)
#   kl_uniform   baseline exploration, reference spread over the legal actions
#   kl_none      baseline exploration, protection switched off
#
# The core comparison (pairing / shuffle / base) gets two seeds; the two KL
# groups get one seed and run last, so the core comparison is complete even if
# the queue is cut short.
set -u
cd /home/jxy/O2O-MARL
export CUDA_VISIBLE_DEVICES=4
export SC2PATH=/home/jxy/StarCraftII
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export NUMEXPR_NUM_THREADS=8
PY=/home/jxy/miniconda3/envs/o2o-marl/bin/python
CFG=configs/exp3_3s_vs_5z.yaml
LOGDIR=logs/exp3
TMAX=1000000
TEST_INTERVAL=20000
mkdir -p "$LOGDIR"

echo "queue started $(date)" >> "$LOGDIR/queue.log"
while pgrep -f 'run_exp2_gpu4[.]sh' > /dev/null; do sleep 60; done
echo "experiment 2 queue finished, starting experiment 3 $(date)" >> "$LOGDIR/queue.log"

run_one() {
  local arm=$1 seed=$2 extra
  case "$arm" in
    pairing)    extra="sage.explore_mode=pairing" ;;
    shuffle)    extra="sage.explore_mode=pairing_shuffle" ;;
    base)       extra="sage.explore_mode=uniform" ;;
    kl_uniform) extra="sage.explore_mode=uniform sage.reference_mode=uniform" ;;
    kl_none)    extra="sage.explore_mode=uniform sage.kl_mode=none" ;;
  esac
  local dir="checkpoints/exp3_${arm}_3s_vs_5z/seed${seed}"
  mkdir -p "$dir"
  echo "start $arm seed$seed $(date)" >> "$LOGDIR/queue.log"
  $PY train.py --config "$CFG" \
    seed=$seed \
    checkpoint_dir="$dir" \
    log_path="$dir/online.jsonl" \
    system_name="exp3_${arm}_3s_vs_5z_seed${seed}" \
    t_max=$TMAX test_interval=$TEST_INTERVAL \
    $extra > "$LOGDIR/${arm}_seed${seed}.out" 2>&1
  echo "done $arm seed$seed exit=$? $(date)" >> "$LOGDIR/queue.log"
}

wave() {
  for job in "$@"; do
    run_one "${job%%:*}" "${job##*:}" &
  done
  wait
  echo "wave finished $(date): $*" >> "$LOGDIR/queue.log"
}

wave pairing:1 shuffle:1 base:1
wave pairing:2 shuffle:2 base:2
wave kl_uniform:1 kl_none:1

echo "queue finished $(date)" >> "$LOGDIR/queue.log"
