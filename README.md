# Download Dataset
```shell
# optical- optical dataset
modelscope download --dataset Douhuanmin/Change-Detection-Domain-Generalization cliped_ds.zip --local_dir ./dir
# multi-modal dataset
modelscope download --dataset Douhuanmin/multimodal-change-detection ds.zip --local_dir ./dir
```

# for fast validation 
```shell
python data_preprocessing.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds LEVIR_CD
python data_preprocessing.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds WHU
python data_preprocessing.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds SYSU
python data_preprocessing.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS
```


# training
```shell 
python {method}/{paragdim}.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD SYSU --target_ds WHU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python {method}/{paragdim}.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds SYSU LEVIR_CD SYSU --target_ds NJDS --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python {method}/{paragdim}.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD WHU --target_ds SYSU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python {method}/{paragdim}.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS SYSU WHU --target_ds LEVIR --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

# BIT FedAvg
python /root/re1_fed_cd/BIT/FedAvg_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD SYSU --target_ds WHU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/BIT/FedAvg_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds SYSU LEVIR_CD SYSU --target_ds NJDS --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/BIT/FedAvg_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD WHU --target_ds SYSU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/BIT/FedAvg_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS SYSU WHU --target_ds LEVIR --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

# BIT centralized
python /root/re1_fed_cd/BIT/centralized_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD SYSU --target_ds WHU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/BIT/centralized_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds SYSU LEVIR_CD SYSU --target_ds NJDS --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/BIT/centralized_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD WHU --target_ds SYSU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/BIT/centralized_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS SYSU WHU --target_ds LEVIR --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1


# CDDGNet FedAvg
python /root/re1_fed_cd/CDDGNet/FedAvg_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD SYSU --target_ds WHU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/CDDGNet/FedAvg_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds SYSU LEVIR_CD SYSU --target_ds NJDS --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/CDDGNet/FedAvg_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD WHU --target_ds SYSU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/CDDGNet/FedAvg_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS SYSU WHU --target_ds LEVIR --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

# CDDGNet centralized
python /root/re1_fed_cd/CDDGNet/centralized_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD SYSU --target_ds WHU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/CDDGNet/centralized_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds SYSU LEVIR_CD SYSU --target_ds NJDS --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/CDDGNet/centralized_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS LEVIR_CD WHU --target_ds SYSU --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1

python /root/re1_fed_cd/CDDGNet/centralized_train.py --data_root /root/autodl-tmp/cliped_ds/ --source_ds NJDS SYSU WHU --target_ds LEVIR --epoch 200 --batch_size 128 --num_workers 16 --fp16 True --amp_dtype bfloat16 --interval 1
```
## Make prior feature
```shell
cd /root/re1_fed_cd

ls sam_vit_h_4b8939.pth 2>/dev/null || curl -L -o sam_vit_h_4b8939.pth \
  "https://modelscope.cn/api/v1/models/yatengLG/ISAT_with_segment_anything_checkpoints/repo?Revision=master&FilePath=checkpoints%2Fsam_vit_h_4b8939.pth"

mkdir -p /root/autodl-tmp/sam_priors_train
for ds in NJDS LEVIR_CD WHU NJDS; do
  python analysis/precompute_sam_priors.py --dataset $ds --phase train \
    --data_root /root/autodl-tmp/cliped_ds/ --out_dir /root/autodl-tmp/sam_priors_train
done

ls /root/autodl-tmp/sam_priors_train | wc -l
for ds in NJDS LEVIR_CD WHU; do ls /root/autodl-tmp/cliped_ds/$ds/train/A | wc -l; done
```


## Training With VFM distillation
```shell
python /root/re1_fed_cd/BIT/centralized_teacher_train.py \
  --data_root /root/autodl-tmp/cliped_ds/ \
  --source_ds NJDS LEVIR_CD WHU --target_ds SYSU \
  --epochs 100 --batch_size 128 --num_workers 12 \
  --fp16 True --amp_dtype bfloat16 --interval 1 --eff-batch 128 \
  --sam_prior_dir /root/autodl-tmp/sam_priors_train \
  --distill-weight 0.1


cd /root/autodl-tmp/re1_fed_cd
for DS in NJDS LEVIR_CD WHU; do
  python analysis/precompute_priors.py --teacher dinov3_vitl16 \
      --dataset $DS --phase train \
      --data_root /root/autodl-tmp/cliped_ds/ \
      --out_dir  /root/autodl-tmp/dinov3_priors_train
done
```


## Do Zero Shot Segment Any Change

```shell
# 服务器需要先装 torchange(+ ever-beta 修复,和 Mac 同一套)
# SAM 权重(vit_h 2.4GB / vit_b 375MB)首次运行自动从 ModelScope 镜像下载,
# 缺失/不完整会断点续传;完整则跳过

# ---- vit_h(AnyChange 论文配置,最终报数用这个)----
python analysis/anychange_zeroshot_eval.py \
    --data_root /root/autodl-tmp/cliped_ds/ \
    --datasets SYSU NJDS LEVIR_CD WHU \
    --phase test \
    --model vit_h \
    --embed_cache /root/autodl-tmp/emb_anychange_zs \
    --points_per_batch 512

# ---- vit_b(轻量,用来快速迭代/扫 --conf_thresh)----
python analysis/anychange_zeroshot_eval.py \
    --data_root /root/autodl-tmp/cliped_ds/ \
    --datasets SYSU NJDS LEVIR_CD WHU \
    --phase test \
    --model vit_b \
    --embed_cache /root/autodl-tmp/emb_anychange_zs \
    --points_per_batch 512

# ---- vit_b (from segment Any Change)
python analysis/anychange_zeroshot_eval.py \
    --data_root /root/autodl-tmp/cliped_ds/ \
    --datasets SYSU \
    --model vit_h \
    --points_per_side 64 \
    --stability 0.8 \
    --conf_thresh 155 \
    --points_per_batch 512 \
    --embed_cache /root/autodl-tmp/emb_anychange_zs \
    --out_dir results/anychange_zs_pps64-stab0.80-ct155
```

两个版本的输出文件都带模型后缀(`{ds}_{phase}_{model}.jsonl/.json`),共用同一个
`--out_dir`(默认 `results/anychange_zeroshot/`)和 `--embed_cache` 不会互相覆盖;
embedding 缓存目录也按模型隔离。每个数据集一个 jsonl,支持断点续跑(重跑同一条
命令跳过已完成的 pair)。显存够的话两个版本可以开两个 tmux 窗格并行(vit_b ~3GB,
vit_h ~6GB);`--points_per_batch 512` 是 GPU 上的最大安全提速项(torchange 默认 64,
即每图 16 次解码调用);`--amp` 可再叠加 bf16。指标口径与训练评测一致
(`utils.tools.MetricsAccumulator`:P/R/F1/IoU/mIoU/OA/Kappa),汇总在
`results/anychange_zeroshot/summary_test.csv`。