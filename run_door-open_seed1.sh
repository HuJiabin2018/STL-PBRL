#!/bin/bash
# 文件名建议：run_door-open_once_seed1_TF1000_RB10.sh
# 目的：所有方法在 metaworld_door-open-v2 上跑一次，seed=1，TF1000 RB10
# 每个实验记录开始/结束时间 + time 耗时

set -e  # 任一命令出错就停止（可删除此行如果希望继续执行）

# 日志文件带时间戳，避免覆盖
LOGFILE="door-open_seed1_TF1000_RB10_$(date +%Y%m%d_%H%M%S).log"

echo "所有实验开始于: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
echo "环境: metaworld_door-open-v2" | tee -a "$LOGFILE"
echo "seed: 1" | tee -a "$LOGFILE"
echo "反馈设置: max_feedback=1000, reward_batch=10, reward_update=10, feed_type=1" | tee -a "$LOGFILE"
echo "----------------------------------------" | tee -a "$LOGFILE"

# 公共参数（大部分方法使用）
COMMON_ARGS="num_unsup_steps=9000 num_train_steps=1000000 \
agent.params.actor_lr=0.0003 agent.params.critic_lr=0.0003 \
agent.params.batch_size=512 \
double_q_critic.params.hidden_dim=256 double_q_critic.params.hidden_depth=3 \
diag_gaussian_actor.params.hidden_dim=256 diag_gaussian_actor.params.hidden_depth=3 \
num_interact=5000 max_feedback=1000 reward_batch=10 reward_update=10 feed_type=1"


# ────────────────────────────────────────────────
# 3. train_PEBBLE.py
# ────────────────────────────────────────────────
echo "" | tee -a "$LOGFILE"
echo "===== 开始运行: train_PEBBLE.py =====" | tee -a "$LOGFILE"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
{ time python train_PEBBLE.py \
    env=metaworld_door-open-v2 seed=1 \
    ${COMMON_ARGS} \
; } 2>&1 | tee -a "$LOGFILE"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
echo "----------------------------------------" | tee -a "$LOGFILE"

# ────────────────────────────────────────────────
# 4. train_PEBBLE_self.py
# ────────────────────────────────────────────────
echo "" | tee -a "$LOGFILE"
echo "===== 开始运行: train_PEBBLE_self.py =====" | tee -a "$LOGFILE"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
{ time python train_PEBBLE_self.py \
    env=metaworld_door-open-v2 seed=1 \
    ${COMMON_ARGS} \
; } 2>&1 | tee -a "$LOGFILE"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
echo "----------------------------------------" | tee -a "$LOGFILE"

# ────────────────────────────────────────────────
# 5. train_MRN_self.py
# ────────────────────────────────────────────────
echo "" | tee -a "$LOGFILE"
echo "===== 开始运行: train_MRN_self.py =====" | tee -a "$LOGFILE"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
{ time python train_MRN_self.py \
    env=metaworld_door-open-v2 seed=1 \
    ${COMMON_ARGS} \
    num_meta_steps=10000 \
; } 2>&1 | tee -a "$LOGFILE"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
echo "----------------------------------------" | tee -a "$LOGFILE"

# ────────────────────────────────────────────────
# 6. train_MRN.py
# ────────────────────────────────────────────────
echo "" | tee -a "$LOGFILE"
echo "===== 开始运行: train_MRN.py =====" | tee -a "$LOGFILE"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
{ time python train_MRN.py \
    env=metaworld_door-open-v2 seed=1 \
    ${COMMON_ARGS} \
    num_meta_steps=10000 \
; } 2>&1 | tee -a "$LOGFILE"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
echo "----------------------------------------" | tee -a "$LOGFILE"

# ────────────────────────────────────────────────
# 7. train_PEBBLE_semi_dataaug.py
# ────────────────────────────────────────────────
echo "" | tee -a "$LOGFILE"
echo "===== 开始运行: train_PEBBLE_semi_dataaug.py =====" | tee -a "$LOGFILE"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
{ time python train_PEBBLE_semi_dataaug.py \
    env=metaworld_door-open-v2 seed=1 \
    ${COMMON_ARGS} \
    inv_label_ratio=10 threshold_u=0.999 mu=4 \
; } 2>&1 | tee -a "$LOGFILE"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
echo "----------------------------------------" | tee -a "$LOGFILE"

# ────────────────────────────────────────────────
# 8. train_PEBBLE_semi_dataaug_surf.py
# ────────────────────────────────────────────────
echo "" | tee -a "$LOGFILE"
echo "===== 开始运行: train_PEBBLE_semi_dataaug_self.py =====" | tee -a "$LOGFILE"
echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
{ time python train_PEBBLE_semi_dataaug_self.py \
    env=metaworld_door-open-v2 seed=1 \
    ${COMMON_ARGS} \
    inv_label_ratio=10 threshold_u=0.999 mu=4 \
; } 2>&1 | tee -a "$LOGFILE"
echo "结束时间: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
echo "----------------------------------------" | tee -a "$LOGFILE"

echo "" | tee -a "$LOGFILE"
echo "所有实验全部完成于: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOGFILE"
echo "日志已保存至: $LOGFILE" | tee -a "$LOGFILE"