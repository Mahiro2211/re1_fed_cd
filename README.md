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

## Training With VFM distillation
```shell
python /root/re1_fed_cd/BIT/centralized_teacher_train.py \
  --data_root /root/autodl-tmp/cliped_ds/ \
  --source_ds NJDS LEVIR_CD WHU --target_ds SYSU \
  --epochs 100 --batch_size 128 --num_workers 12 \
  --fp16 True --amp_dtype bfloat16 --interval 1 --eff-batch 128 \
  --sam_prior_dir /root/autodl-tmp/sam_priors_train \
  --distill-weight 0.1
```
