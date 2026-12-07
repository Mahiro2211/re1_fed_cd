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
## Do Zero Shot
```shell
# 服务器需要先装 torchange(+ ever-beta 修复,和 Mac 同一套)
python analysis/anychange_zeroshot_eval.py \
    --data_root /root/autodl-tmp/cliped_ds/ \
    --datasets SYSU NJDS LEVIR_CD WHU \
    --phase test
```