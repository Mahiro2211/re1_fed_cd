#!/bin/bash
# BIT: FedAvg + FedProx + FedNova + centralized, 每个数据集轮流做 target（4 折交叉域）
# 已修正: --epochs(原 --epoch)、CDD 重复源补 WHU、target LEVIR -> LEVIR_CD
# set -e: 任何一条失败立即停止
set -e

DS_ROOT=~/dataset/cliped_ds/
COMMON="--data_root ${DS_ROOT} --epochs 50 --batch_size 128 --num_workers 4 --fp16 True --amp_dtype bfloat16 --interval 1"

# BIT FedAvg
python ~/re1_fed_cd/BIT/FedAvg_train.py $COMMON --source_ds SYSU LEVIR_CD CDD --target_ds WHU
python ~/re1_fed_cd/BIT/FedAvg_train.py $COMMON --source_ds WHU LEVIR_CD CDD --target_ds SYSU
python ~/re1_fed_cd/BIT/FedAvg_train.py $COMMON --source_ds SYSU LEVIR_CD WHU --target_ds CDD
python ~/re1_fed_cd/BIT/FedAvg_train.py $COMMON --source_ds SYSU CDD WHU --target_ds LEVIR_CD

# BIT FedProx (proximal 项 mu=0.2 默认开启, 本地配方与 FedAvg 一致)
python ~/re1_fed_cd/BIT/FedProx_train.py $COMMON --source_ds SYSU LEVIR_CD CDD --target_ds WHU
python ~/re1_fed_cd/BIT/FedProx_train.py $COMMON --source_ds WHU LEVIR_CD CDD --target_ds SYSU
python ~/re1_fed_cd/BIT/FedProx_train.py $COMMON --source_ds SYSU LEVIR_CD WHU --target_ds CDD
python ~/re1_fed_cd/BIT/FedProx_train.py $COMMON --source_ds SYSU CDD WHU --target_ds LEVIR_CD

# BIT FedNova (tau 归一化聚合)
python ~/re1_fed_cd/BIT/FedNova_train.py $COMMON --source_ds SYSU LEVIR_CD CDD --target_ds WHU
python ~/re1_fed_cd/BIT/FedNova_train.py $COMMON --source_ds WHU LEVIR_CD CDD --target_ds SYSU
python ~/re1_fed_cd/BIT/FedNova_train.py $COMMON --source_ds SYSU LEVIR_CD WHU --target_ds CDD
python ~/re1_fed_cd/BIT/FedNova_train.py $COMMON --source_ds SYSU CDD WHU --target_ds LEVIR_CD

# BIT centralized
python ~/re1_fed_cd/BIT/centralized_train.py $COMMON --source_ds SYSU LEVIR_CD CDD --target_ds WHU
    python ~/re1_fed_cd/BIT/centralized_teacher_train.py --epochs 50 --batch_size 128 --num_workers 4 --fp16 True --amp_dtype bfloat16 --interval 1 --source_ds SYSU LEVIR_CD CDD --target_ds WHU
python ~/re1_fed_cd/BIT/centralized_train.py $COMMON --source_ds WHU LEVIR_CD CDD --target_ds SYSU
python ~/re1_fed_cd/BIT/centralized_train.py $COMMON --source_ds SYSU LEVIR_CD WHU --target_ds CDD
python ~/re1_fed_cd/BIT/centralized_train.py $COMMON --source_ds SYSU CDD WHU --target_ds LEVIR_CD
