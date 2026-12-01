#!/bin/bash
# BIT: FedAvg + centralized, 每个数据集轮流做 target（4 折交叉域）
# 已修正: --epochs(原 --epoch)、SYSU 重复源补 WHU、target LEVIR -> LEVIR_CD
# set -e: 任何一条失败立即停止
set -e

DS_ROOT=/root/autodl-tmp/cliped_ds/
COMMON="--data_root ${DS_ROOT} --epochs 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1"

# BIT FedAvg
python /root/re1_fed_cd/BIT/FedAvg_train.py $COMMON --source_ds NJDS LEVIR_CD SYSU --target_ds WHU
python /root/re1_fed_cd/BIT/FedAvg_train.py $COMMON --source_ds WHU LEVIR_CD SYSU --target_ds NJDS
python /root/re1_fed_cd/BIT/FedAvg_train.py $COMMON --source_ds NJDS LEVIR_CD WHU --target_ds SYSU
python /root/re1_fed_cd/BIT/FedAvg_train.py $COMMON --source_ds NJDS SYSU WHU --target_ds LEVIR_CD

# BIT centralized
python /root/re1_fed_cd/BIT/centralized_train.py $COMMON --source_ds NJDS LEVIR_CD SYSU --target_ds WHU
python /root/re1_fed_cd/BIT/centralized_train.py $COMMON --source_ds WHU LEVIR_CD SYSU --target_ds NJDS
python /root/re1_fed_cd/BIT/centralized_train.py $COMMON --source_ds NJDS LEVIR_CD WHU --target_ds SYSU
python /root/re1_fed_cd/BIT/centralized_train.py $COMMON --source_ds NJDS SYSU WHU --target_ds LEVIR_CD
