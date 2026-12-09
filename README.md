# Pretrained Weights
预训练权重不入库,统一按 [PRETRAINED_WEIGHTS.md](PRETRAINED_WEIGHTS.md) 的规范下载到约定路径:

| 权重 | 放置路径 | 用途 |
|---|---|---|
| DINOv3 ViT-L/16 SAT-493M | `dinov3_weight/model.safetensors` | `--teacher dinov3_vitl16` / `dinov3_vitl16_vpt` 蒸馏教师 |
| DINOv3 ViT-B/16 LVD-1689M | `dinov3_vitb_weight/model.safetensors` | `--teacher dinov3_vitb16` |
| SAM ViT-H/L/B | 仓库根目录 `sam_vit_*.pth` | `--teacher sam_vit_*` / SAM 先验 / AnyChange zero-shot |
| torchvision ResNet18/34/50 | `~/.cache/torch/`(自动下载) | 学生模型 ImageNet 骨干 |
| VPT prompts(自行训练) | `vpt_ckpts/` | `--teacher dinov3_vitl16_vpt` |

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

## Train with Visual Prompting
```shell
cd ~/re1_fed_cd

# 1. 训练 prompts（实测 ~35 对/s，全部 32,389 对约 15-20 分钟/epoch）
python analysis/train_vpt_prompts.py --teacher dinov3_vitl16 \
    --datasets NJDS LEVIR_CD CDD --epochs 1 --batch_size 16 --amp --grad_ckpt

# 2. 用 prompted 教师重算 priors（~21 分钟）
for ds in DSIFN LEVIR_CD GZ; do
  python analysis/precompute_priors.py --dataset $ds --phase train \
      --data_root /home/dhm/dataset/cliped_ds/ \
      --out_dir emb_cache_dinov3_vpt/$ds --teacher dinov3_vitl16_vpt --amp
done
mkdir -p emb_cache_dinov3_vpt/all
ln emb_cache_dinov3_vpt/{DSIFN,LEVIR_CD,GZ}/*.safetensors emb_cache_dinov3_vpt/all/

# 3. 学生训练（唯一变化是 teacher 名字；断言链自动校验）
python BIT/centralized_teacher_train.py --epochs 50 --batch_size 128 \
    --num_workers 4 --fp16 True --amp_dtype bfloat16 --interval 1 \
    --source_ds NJDS LEVIR_CD CDD --target_ds WHU \
    --prior_dir emb_cache_dinov3_vpt/all --teacher dinov3_vitl16_vpt
```