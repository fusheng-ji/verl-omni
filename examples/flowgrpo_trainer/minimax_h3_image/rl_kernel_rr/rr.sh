#!/bin/bash
# R/R arm of the RFC #738 H3-Image 100-step comparison, shaped like the stock arm's T22 script (t22.sh):
# the same recipe settings, prompts, reward shim, step count, epochs, sampling and summary, through
# run_minimax_h3_image_lora_rl_kernel_rr.sh (RL-Kernel actor grid + strict vLLM-Omni rollout).
#   bash rr.sh                    # 100 steps
#   STEPS=4 bash rr.sh            # a short check (OUT must then be a different folder)
# The gate adds the R/R one to T22's: rollout_corr/rr_gate_pass == 1 at every step (every SDE step of
# every trajectory compared, no input, velocity or prev_sample_mean digest differs).
set -u
: "${VO:?vLLM-Omni 6039984e venv}" "${IMGV:?vLLM-Omni serving view of the H3-Image download}"
: "${VERL:?clean checkout of verl at 2b4ed6826}" "${VOMNI:?clean checkout of this verl-omni branch}"
: "${RLK:?RL-Kernel checkout with rl_engine._C built in place}" "${OUT:?results folder}"
: "${T22_DIR:?the T22 handoff folder (data/ and verl_jpeg_reward.py)}"
STEPS=${STEPS:-100}
EPOCHS=$(( (STEPS + 1) / 2 ))
TRAIN_TIMEOUT=${TRAIN_TIMEOUT:-18000}
EXTRA=${EXTRA:-}
VERL_SHA=2b4ed6826a39205838d0ca004bdd942334dbe4b6
HERE=$(cd "$(dirname "$0")" && pwd)
PY=$VO/bin/python
mkdir -p $OUT
[ -z "$(ls -A $OUT 2>/dev/null)" ] || { echo "OUT must be empty: $OUT"; exit 1; }
[ "$(git -C $VERL rev-parse HEAD)" = $VERL_SHA ] || { echo "VERL must be at $VERL_SHA"; exit 1; }
{ echo "verl $VERL_SHA dirty_before=$(git -C $VERL status --porcelain --untracked-files=no | wc -l)"
  echo "verl-omni $(git -C $VOMNI rev-parse HEAD) dirty_before=$(git -C $VOMNI status --porcelain --untracked-files=no | wc -l)"
  echo "rl-kernel $(git -C $RLK rev-parse HEAD) dirty_before=$(git -C $RLK status --porcelain --untracked-files=no | wc -l)"; } > $OUT/commits.txt
grep -q 'dirty_before=[1-9]' $OUT/commits.txt && { echo "a checkout is modified"; cat $OUT/commits.txt; exit 1; }
echo "STEPS=$STEPS EPOCHS=$EPOCHS TRAIN_TIMEOUT=$TRAIN_TIMEOUT EXTRA=$EXTRA" > $OUT/argv.txt

unset PYTORCH_CUDA_ALLOC_CONF RAY_ADDRESS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES
export PATH=$VO/bin:$PATH PYTHONPATH=$VOMNI:$VERL PYTHONNOUSERSITE=1 RL_KERNEL_ROOT=$RLK
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0 WANDB_MODE=disabled
export OMP_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TMPDIR=${RR_TMP:-/tmp}/rr.$$; mkdir -p $TMPDIR; export RAY_TMPDIR=$TMPDIR
trap 'rm -rf "${TMPDIR:?}"' EXIT
# One ptxas for every process (vLLM's FlashInfer import pins Triton to the PATH's ptxas on CUDA 13: the
# actor must use the same one, or the strict Triton kernels' bits can differ); node-local Triton cache.
PTXAS=$(command -v ptxas) || { echo "no ptxas on PATH"; exit 1; }
export TRITON_PTXAS_BLACKWELL_PATH=$PTXAS TRITON_PTXAS_PATH=$PTXAS TRITON_CACHE_DIR=$TMPDIR/triton
export MODEL_PATH=$IMGV ACTOR_PATH=$IMGV/transformer_diffusers
export TRAIN_FILES=$T22_DIR/data/train.parquet VAL_FILES=$T22_DIR/data/test.parquet OUTPUT_DIR=$TMPDIR/run
export NUM_DEVICES=4 ROLLOUT_TP=2 TOTAL_TRAINING_STEPS=$STEPS

(cd $TMPDIR && PYTHONPATH=$VOMNI:$VERL:$RLK $PY - > $OUT/env.txt 2>&1 <<PY
import os, torch, diffusers, vllm, vllm_omni, transformers, ray, verl, verl_omni, rl_engine, rl_engine._C as c
p = os.path.realpath
print("torch", torch.__version__, "diffusers", diffusers.__version__, "vllm", vllm.__version__,
      "vllm_omni", vllm_omni.__version__, "transformers", transformers.__version__, "ray", ray.__version__)
print("gpu", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), "count", torch.cuda.device_count(),
      "total_gib", round(torch.cuda.mem_get_info()[1] / 2**30, 2))
print("verl_from_checkout", p(verl.__file__).startswith(p("$VERL")))
print("verl_omni_from_checkout", p(verl_omni.__file__).startswith(p("$VOMNI")))
print("rl_engine_from_checkout", p(rl_engine.__file__).startswith(p("$RLK")) and p(c.__file__).startswith(p("$RLK")))
print("ptxas", os.path.basename(os.environ["TRITON_PTXAS_BLACKWELL_PATH"]))
PY
)
for k in verl_from_checkout verl_omni_from_checkout rl_engine_from_checkout; do
  grep -q "$k True" $OUT/env.txt || { echo "$k is not True"; cat $OUT/env.txt; exit 1; }
done
nvidia-smi > $OUT/nvidia-smi.txt
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -lms 5000 > $OUT/smi.csv &
smi=$!
(while true; do free -m | awk -v t=$(date +%s) '/^Mem:/ {print t "," $3}'; sleep 30; done) > $OUT/host-used-mib.csv &
host=$!

echo "train start $(date +%s)" > $OUT/phases.txt
(cd $VOMNI && timeout $TRAIN_TIMEOUT bash examples/flowgrpo_trainer/minimax_h3_image/run_minimax_h3_image_lora_rl_kernel_rr.sh \
  actor_rollout_ref.rollout.pipeline.height=512 actor_rollout_ref.rollout.pipeline.width=512 \
  trainer.test_freq=-1 trainer.save_freq=-1 trainer.val_before_train=False trainer.total_epochs=$EPOCHS \
  reward.custom_reward_function.path=$T22_DIR/verl_jpeg_reward.py $EXTRA > $OUT/train.log 2>&1)
echo "train exit=$?" > $OUT/train_rc.txt
echo "train end $(date +%s)" >> $OUT/phases.txt
kill $smi $host 2>/dev/null
{ echo "verl dirty_after=$(git -C $VERL status --porcelain --untracked-files=no | wc -l)"
  echo "verl-omni dirty_after=$(git -C $VOMNI status --porcelain --untracked-files=no | wc -l)"
  echo "rl-kernel dirty_after=$(git -C $RLK status --porcelain --untracked-files=no | wc -l)"; } >> $OUT/commits.txt
$PY -I $HERE/rr_summary.py $OUT $STEPS | tee $OUT/summary.txt
