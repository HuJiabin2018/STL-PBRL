#!/usr/bin/env bash
set -euo pipefail

SEEDS=(12345 1234 123 12 1)

for SEED in "${SEEDS[@]}"; do
  echo "=== Running seed ${SEED} ==="
  python train_MRN_BC.py \
    env=metaworld_button-press-v2 \
    seed="${SEED}" \
    agent.params.actor_lr=0.0003 \
    agent.params.critic_lr=0.0003 \
    num_unsup_steps=9000 \
    num_train_steps=1000000 \
    agent.params.batch_size=512 \
    double_q_critic.params.hidden_dim=256 \
    double_q_critic.params.hidden_depth=3 \
    diag_gaussian_actor.params.hidden_dim=256 \
    diag_gaussian_actor.params.hidden_depth=3 \
    num_interact=5000 \
    max_feedback=100 \
    reward_batch=5 \
    reward_update=10 \
    feed_type=1 \
    num_meta_steps=10000
done

