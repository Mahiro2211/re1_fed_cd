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