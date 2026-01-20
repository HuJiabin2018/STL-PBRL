#!/usr/bin/env bash
# 动态匹配 max_feedback 版本
# 用法示例：
#   ./run_bc.sh                      # 用默认映射，跑全部环境
#   ./run_bc.sh all                  # 等同于上面
#   ./run_bc.sh hammer drawer        # 跑指定环境，用默认 max_feedback
#   ./run_bc.sh hammer=2500 door:800 # 临时覆盖某些环境的 max_feedback
#   ./run_bc.sh window@500 drawer    # 混合（部分覆盖，部分默认）

set -euo pipefail

# ========== 默认环境与 max_feedback 映射 ==========
# Button Sweep Into Hammer Door Window Drawer
# TF100 TF4000 TF10000 TF1000 TF100 TF1000  （TF 映射到 max_feedback）
declare -A FEEDBACK_MAP=(
  [button-press]=100
  [sweep-into]=4000
  [hammer]=10000
  [door-open]=1000
  [window-open]=100
  [drawer-open]=1000
)

# 默认全量环境顺序（无参或传 all 时使用）
DEFAULT_ENVS=(button-press sweep-into hammer door-open window-open drawer-open)

# ========== 解析命令行参数 ==========
# 支持三种覆盖写法： "=", ":", "@"
declare -A OVERRIDES=()   # 记录命令行覆盖的 max_feedback
REQUESTED_ENVS=()

if [ $# -eq 0 ] || { [ $# -eq 1 ] && [ "$1" = "all" ]; }; then
  REQUESTED_ENVS=("${DEFAULT_ENVS[@]}")
else
  for arg in "$@"; do
    if [ "$arg" = "all" ]; then
      REQUESTED_ENVS=("${DEFAULT_ENVS[@]}")
      continue
    fi

    if [[ "$arg" =~ ^([^=:@]+)[=:@]([0-9]+)$ ]]; then
      env_name="${BASH_REMATCH[1]}"
      fb_val="${BASH_REMATCH[2]}"
      REQUESTED_ENVS+=("$env_name")
      OVERRIDES["$env_name"]="$fb_val"
    else
      REQUESTED_ENVS+=("$arg")
    fi
  done
fi

# ========== 决定每个环境的 max_feedback ==========
RESOLVED_ENVS=()
RESOLVED_FB=()

for env in "${REQUESTED_ENVS[@]}"; do
  if [ -n "${OVERRIDES[$env]+set}" ]; then
    fb="${OVERRIDES[$env]}"
  else
    if [ -z "${FEEDBACK_MAP[$env]+set}" ]; then
      echo "❌ 未知环境：$env"
      echo "   解决方案：用 'env=数值' 临时覆盖，或把该环境加入 FEEDBACK_MAP。"
      echo "   已知环境：${!FEEDBACK_MAP[@]}"
      exit 1
    fi
    fb="${FEEDBACK_MAP[$env]}"
  fi
  RESOLVED_ENVS+=("$env")
  RESOLVED_FB+=("$fb")
done

# ========== 其他训练超参（保持不变，可按需改） ==========
SEEDS=(12345 1234 123 12 1)

ACTOR_LR=0.0003
CRITIC_LR=0.0003
NUM_UNSUP_STEPS=9000
NUM_TRAIN_STEPS=1000000
BATCH_SIZE=512
CRITIC_HIDDEN_DIM=256
CRITIC_HIDDEN_DEPTH=3
ACTOR_HIDDEN_DIM=256
ACTOR_HIDDEN_DEPTH=3
NUM_INTERACT=5000
REWARD_BATCH=10
REWARD_UPDATE=10
FEED_TYPE=1
NUM_META_STEPS=10000

# ========== 开跑 ==========
for idx in "${!RESOLVED_ENVS[@]}"; do
  ENV="${RESOLVED_ENVS[$idx]}"
  MAXFB="${RESOLVED_FB[$idx]}"

  for SEED in "${SEEDS[@]}"; do
    echo "==== Running env=$ENV seed=$SEED max_feedback=$MAXFB ===="
    python train_MRN_BC.py \
      env="metaworld_${ENV}-v2" \
      seed="$SEED" \
      agent.params.actor_lr="$ACTOR_LR" \
      agent.params.critic_lr="$CRITIC_LR" \
      num_unsup_steps="$NUM_UNSUP_STEPS" \
      num_train_steps="$NUM_TRAIN_STEPS" \
      agent.params.batch_size="$BATCH_SIZE" \
      double_q_critic.params.hidden_dim="$CRITIC_HIDDEN_DIM" \
      double_q_critic.params.hidden_depth="$CRITIC_HIDDEN_DEPTH" \
      diag_gaussian_actor.params.hidden_dim="$ACTOR_HIDDEN_DIM" \
      diag_gaussian_actor.params.hidden_depth="$ACTOR_HIDDEN_DEPTH" \
      num_interact="$NUM_INTERACT" \
      max_feedback="$MAXFB" \
      reward_batch="$REWARD_BATCH" \
      reward_update="$REWARD_UPDATE" \
      feed_type="$FEED_TYPE" \
      num_meta_steps="$NUM_META_STEPS"
  done
done

