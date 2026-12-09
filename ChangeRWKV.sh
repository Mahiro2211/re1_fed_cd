#!/bin/bash
# ChangeRWKV: FedAvg + FedProx + FedNova + centralized, 每个数据集轮流做 target（4 折交叉域）
# 与 BIT.sh / CDDGNet.sh 同一套配方与 transform; 骨干默认 changerwkv (VRWKV tiny)
# 注意: VRWKV 的 WKV CUDA kernel 首次运行时会即时编译;
#       若 bfloat16 与自定义 kernel 不兼容, 把 --amp_dtype 改成 float16 或加 --fp16 False
# set -e: 任何一条失败立即停止
set -e

DS_ROOT=~/dataset/cliped_ds/
COMMON="--data_root ${DS_ROOT} --epochs 50 --batch_size 16 --num_workers 4 --fp16 True --amp_dtype bfloat16 --interval 1"

# ChangeRWKV FedAvg
python ~/re1_fed_cd/ChangeRWKV/FedAvg_train.py $COMMON --source_ds NJDS LEVIR_CD CDD --target_ds WHU
python ~/re1_fed_cd/ChangeRWKV/FedAvg_train.py $COMMON --source_ds WHU LEVIR_CD CDD --target_ds NJDS
python ~/re1_fed_cd/ChangeRWKV/FedAvg_train.py $COMMON --source_ds NJDS LEVIR_CD WHU --target_ds CDD
python ~/re1_fed_cd/ChangeRWKV/FedAvg_train.py $COMMON --source_ds NJDS CDD WHU --target_ds LEVIR_CD

# ChangeRWKV FedProx (proximal 项 mu=0.2 默认开启, 本地配方与 FedAvg 一致)
python ~/re1_fed_cd/ChangeRWKV/FedProx_train.py $COMMON --source_ds NJDS LEVIR_CD CDD --target_ds WHU
python ~/re1_fed_cd/ChangeRWKV/FedProx_train.py $COMMON --source_ds WHU LEVIR_CD CDD --target_ds NJDS
python ~/re1_fed_cd/ChangeRWKV/FedProx_train.py $COMMON --source_ds NJDS LEVIR_CD WHU --target_ds CDD
python ~/re1_fed_cd/ChangeRWKV/FedProx_train.py $COMMON --source_ds NJDS CDD WHU --target_ds LEVIR_CD

# ChangeRWKV FedNova (tau 归一化聚合)
python ~/re1_fed_cd/ChangeRWKV/FedNova_train.py $COMMON --source_ds NJDS LEVIR_CD CDD --target_ds WHU
python ~/re1_fed_cd/ChangeRWKV/FedNova_train.py $COMMON --source_ds WHU LEVIR_CD CDD --target_ds NJDS
python ~/re1_fed_cd/ChangeRWKV/FedNova_train.py $COMMON --source_ds NJDS LEVIR_CD WHU --target_ds CDD
python ~/re1_fed_cd/ChangeRWKV/FedNova_train.py $COMMON --source_ds NJDS CDD WHU --target_ds LEVIR_CD

# ChangeRWKV centralized
python ~/re1_fed_cd/ChangeRWKV/centralized_train.py $COMMON --source_ds NJDS LEVIR_CD CDD --target_ds WHU
python ~/re1_fed_cd/ChangeRWKV/centralized_train.py $COMMON --source_ds WHU LEVIR_CD CDD --target_ds NJDS
python ~/re1_fed_cd/ChangeRWKV/centralized_train.py $COMMON --source_ds NJDS LEVIR_CD WHU --target_ds CDD
python ~/re1_fed_cd/ChangeRWKV/centralized_train.py $COMMON --source_ds NJDS CDD WHU --target_ds LEVIR_CD
