#!/bin/bash
# SYSU 试点: AnyChange 伪标签协同训练 (2026-12-07 决定: 老师 = vit_b + 默认配置)
# 参考行 = 已有全量结果 SYSU test F1 0.3153 (results/anychange_zeroshot/SYSU_test_vit_b.jsonl)
# 注意: 不能在 JupyterLab 终端前台跑, 会被 Ctrl-Z 静默挂起; 用
#   cd /root/re1_fed_cd && nohup bash SYSU_pilot.sh > logs/sysu_pilot.log 2>&1 &
# 已修正: stage1 不开 --embed_cache (SYSU train 12000 对 x 4MB = 48G > 数据盘剩余 40G)
# set -e: 任何一条失败立即停止
set -e

DS_ROOT=/root/autodl-tmp/cliped_ds/

# stage 1: 老师伪标签, SYSU train (12000 对, ~8.5h; 默认配置 pps32/stab0.95/ct145 即脚本默认值)
# --save_masks: 每对落盘 0/255 PNG 到 results/anychange_zeroshot/masks_SYSU_train_vit_b/
python /root/re1_fed_cd/analysis/anychange_zeroshot_eval.py \
    --data_root ${DS_ROOT} \
    --datasets SYSU --phase train \
    --model vit_b \
    --points_per_batch 512 \
    --amp --save_masks \
    --out_dir results/anychange_zeroshot

# stage 2: L0 源模型 (NJDS+LEVIR_CD+WHU -> SYSU centralized, 100 epoch 与 round-1 可比, ~2-3h)
# --save_ckpt True: 保存 ckpt/centralized/SYSU/NJDS-LEVIR_CD-WHU/{last,best_*}.pt
python /root/re1_fed_cd/BIT/centralized_train.py \
    --data_root ${DS_ROOT} --epochs 100 --batch_size 128 --num_workers 12 \
    --fp16 True --amp_dtype bfloat16 --interval 1 \
    --source_ds NJDS LEVIR_CD WHU --target_ds SYSU \
    --save_ckpt True

# stage 3: 论文配置 (pps64/stab0.80/ct155) 全量测试集, 作为显式标注的参考行 T1b (~8.4h, amp)
# 复用已有 SYSU_test_vit_b 嵌入缓存 (编码结果与掩码配置无关); 独立 out_dir 防止 stem-resume 混配置
# 16 对同图对比 (2026-12-07): F1 0.496(demo 0.489), 工作点 P0.35/R0.87 vs P0.60/R0.41 —— 哪个强由这一步定
python /root/re1_fed_cd/analysis/anychange_zeroshot_eval.py \
    --data_root ${DS_ROOT} \
    --datasets SYSU --phase test \
    --model vit_b \
    --points_per_side 64 --stability 0.8 --conf_thresh 155 \
    --points_per_batch 512 \
    --embed_cache /root/autodl-tmp/emb_anychange_zs \
    --amp \
    --out_dir results/anychange_zs_pps64-stab0.80-ct155

# stage 4 (占位): L2 伪标签训练器, 待 BIT/centralized_pseudo_train.py 合入后取消注释
# python /root/re1_fed_cd/BIT/centralized_pseudo_train.py \
#     --data_root ${DS_ROOT} --epochs 50 --batch_size 128 --num_workers 12 \
#     --fp16 True --amp_dtype bfloat16 --interval 1 \
#     --source_ds NJDS LEVIR_CD WHU --target_ds SYSU \
#     --init_ckpt ckpt/centralized/SYSU/NJDS-LEVIR_CD-WHU/best.pt \
#     --pseudo_dir results/anychange_zeroshot/masks_SYSU_train_vit_b
