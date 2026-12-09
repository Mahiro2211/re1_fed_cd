# 预训练权重下载规范

所有预训练权重**不入库**(`.gitignore` 已排除 `*.safetensors` / `*.pth` 等),克隆本仓库后按
下表把权重放到约定路径即可。配置类小文件(`config.json` / `preprocessor_config.json` 等)
已随仓库提交,无需重复下载。

| # | 权重 | 本地路径 | 大小 | 用途 |
|---|---|---|---|---|
| 1 | DINOv3 ViT-L/16 SAT-493M | `dinov3_weight/model.safetensors` | ~1.21 GB | 教师 `--teacher dinov3_vitl16` / VPT 教师 `dinov3_vitl16_vpt`(dim 1024) |
| 2 | DINOv3 ViT-B/16 LVD-1689M | `dinov3_vitb_weight/model.safetensors` | ~343 MB | 教师 `--teacher dinov3_vitb16`(dim 768) |
| 3 | SAM ViT-H / L / B | `./sam_vit_h_4b8939.pth` 等(仓库根目录) | 2.4 GB / 1.25 GB / 375 MB | 教师 `--teacher sam_vit_*`(dim 256)、SAM 先验、AnyChange zero-shot |
| 4 | torchvision ResNet18/34/50(ImageNet) | `~/.cache/torch/hub/checkpoints/`(自动) | ~45–170 MB | 各学生模型骨干 `--pretrained True` |
| 5 | VPT prompts(**非下载**,自行训练生成) | `vpt_ckpts/` | — | `--teacher dinov3_vitl16_vpt` |

教师权重缺失时,`teachers/` 注册表会在构建时报错并提示对应目录,不会静默失败。

---

## 1. DINOv3 ViT-L/16 SAT-493M → `dinov3_weight/`

- HF 仓库:`facebook/dinov3-vitl16-pretrain-sat493m`(**gated**,需先登录 HF 并在
  [模型页](https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m)接受 DINOv3 License)
- 卫星遥感预训练(SAT-493M),本项目主力教师;加载走 `transformers>=4.56` 的
  `AutoModel.from_pretrained(..., local_files_only=True)`,归一化统计量从目录内
  `preprocessor_config.json` 读取(该文件已入库)

```bash
pip install -U "huggingface_hub[cli]"
hf auth login            # 或 export HF_TOKEN=hf_xxx

# 只补权重文件(config.json / preprocessor_config.json 已在仓库里):
hf download facebook/dinov3-vitl16-pretrain-sat493m model.safetensors \
    --local-dir dinov3_weight

# 国内镜像(仍需已接受协议的 token):
export HF_ENDPOINT=https://hf-mirror.com
hf download facebook/dinov3-vitl16-pretrain-sat493m model.safetensors \
    --local-dir dinov3_weight
```

> 旧版 huggingface_hub 用 `huggingface-cli download` 代替 `hf download`,参数一致。

## 2. DINOv3 ViT-B/16 LVD-1689M → `dinov3_vitb_weight/`

- HF 仓库:`facebook/dinov3-vitb16-pretrain-lvd1689m`(gated,同样先接受 License)
- 网络图像预训练(LVD-1689M)轻量版,用于快速实验;Meta 未发布 ViT-B 卫星版

```bash
hf download facebook/dinov3-vitb16-pretrain-lvd1689m model.safetensors \
    --local-dir dinov3_vitb_weight
```

## 3. SAM ViT-H / L / B → 仓库根目录

`teachers/sam.py` 与 `analysis/precompute_sam_priors.py` 从**仓库根目录**读取:

```bash
# 官方源(Meta)
curl -L -o sam_vit_h_4b8939.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
curl -L -o sam_vit_l_0b3195.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth
curl -L -o sam_vit_b_01ec64.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

# 国内镜像(ModelScope,任选其一文件替换 URL 中的 FilePath 即可)
curl -L -o sam_vit_h_4b8939.pth \
  "https://modelscope.cn/api/v1/models/yatengLG/ISAT_with_segment_anything_checkpoints/repo?Revision=master&FilePath=checkpoints%2Fsam_vit_h_4b8939.pth"
```

- AnyChange zero-shot(`analysis/anychange_zeroshot_eval.py`)首次运行会自动从
  ModelScope 镜像下载缺失权重并断点续传,可跳过手动下载
- 论文报数用 `vit_h`;`vit_b`(375 MB)用于快速迭代扫参

## 4. torchvision ResNet18/34/50(ImageNet)— 自动

`models/bit_cd.py` 等在 `--pretrained True` 时通过 torchvision weights API 自动下载到
`~/.cache/torch/hub/checkpoints/`,无需手动操作。离线集群可在有网机器上先跑一次训练,
再把该目录拷过去。

## 5. VPT prompts → `vpt_ckpts/`(自行生成)

不是下载项,由 `analysis/train_vpt_prompts.py` 训练产生(产物:`vpt_ckpts/{teacher}.safetensors`
+ `.json` + `.head.safetensors`),被 `dinov3_vitl16_vpt` 教师自动拾取:

```bash
python analysis/train_vpt_prompts.py --teacher dinov3_vitl16 \
    --datasets NJDS LEVIR_CD CDD --epochs 1 --batch_size 16 --amp --grad_ckpt
```

---

## 下载后校验

```bash
ls -l dinov3_weight/model.safetensors        # 1 212 559 808 B (≈1.21 GB)
ls -l dinov3_vitb_weight/model.safetensors   #   342 662 192 B (≈343 MB)
ls -l sam_vit_h_4b8939.pth                   # 2 564 550 877 B (≈2.4 GB)

# 实际加载验证(缺权重会直接报错并提示目录)
python -c "from teachers import get_teacher; get_teacher('dinov3_vitl16').build_encoder('cpu'); print('dinov3_vitl16 OK')"
python -c "from teachers import get_teacher; get_teacher('sam_vit_h').build_encoder('cpu'); print('sam_vit_h OK')"
```

## 替代 checkpoint

`analysis/precompute_priors.py --checkpoint` 可指向任意同格式的权重(HF 格式**目录**、
SAM `.pth` 文件),无需占用约定路径。
