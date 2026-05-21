# Compute the norm stats (only needs to be done once per config)
# uv run scripts/compute_norm_stats.py --config-name=pi05_aloha_single_arm_push_cloth

CUDA_VISIBLE_DEVICES=0,1,2,3  XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py pi05_aloha_single_arm_push_cloth --exp-name=single_arm_aloha_push_sock --overwrite
