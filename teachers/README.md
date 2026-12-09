# 先验蒸馏：换教师 / 接学生指南

先验蒸馏由三个互相解耦的部件组成：

```
教师（teachers/ 注册表）→ 磁盘上的先验文件 → 学生（utils/distillation.py 适配器）
                              ↕
                  losses.PriorDistiller（唯一持有 projector 的地方）
```

训练代码里**不存在任何具体教师/学生的名字**——换任何一侧都不用动训练器和损失。

先验文件格式（稳定契约，教师无关）：

```
{prior_dir}/{图片stem}.safetensors
    't1'            fp16 [1, C, h, w]
    't2'            fp16 [1, C, h, w]
    'original_size' int64 [2]
    'input_size'    int64 [2]   # 编码器侧网格，仅参考
```

## 换教师（三步）

以 DINOv2 为例：

**1. 写 spec** —— 新建 `teachers/dinov2.py`：

```python
from pathlib import Path
from teachers import REPO_ROOT, TeacherSpec, register


def _build_encoder(checkpoint):
    def build(device):
        # 重依赖 import 放在工厂内部
        student = (
            torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14").to(device).eval()
        )

        class Encoder:
            last_input_size = None

            def __call__(self, img_uint8_rgb):  # HWC uint8 → [1, C, h, w]
                ...  # 预处理 + forward + reshape 成空间特征图

        return Encoder()

    return build


register(
    TeacherSpec(
        name="dinov2_vitb14",
        feature_dim=768,
        checkpoint=REPO_ROOT / "dinov2_vitb14_pretrain.pth",
        build_encoder=_build_encoder(REPO_ROOT / "dinov2_vitb14_pretrain.pth"),
    )
)
```

**2. 注册** —— 在 `teachers/__init__.py` 底部加一行 `from teachers import dinov2  # noqa`

**3. 重算先验**：

```bash
python analysis/precompute_priors.py --teacher dinov2_vitb14 \
    --dataset levircd --phase train --data_root ... --out_dir emb_cache/levircd_train_dino
```

训练时 `--teacher dinov2_vitb14 --prior_dir <新目录>`。`--teacher-dim` 要等于
spec 里的 `feature_dim`（本项目约定默认 256，其他教师记得传）。

SAM 权重（vit_h/l/b）国内下载源：ModelScope `yatengLG/ISAT_with_segment_anything_checkpoints`：

```bash
curl -L -o sam_vit_h_4b8939.pth "https://modelscope.cn/api/v1/models/yatengLG/ISAT_with_segment_anything_checkpoints/repo?Revision=master&FilePath=checkpoints%2Fsam_vit_h_4b8939.pth"
```

## 接学生（两步）

以 CDDGNet 为例（已内置 `cddgnet` 适配器，这里演示通用流程）：

**1. 写适配器** —— 契约：`features(model, im1, im2) -> (output, f1, f2)` + `student_dim(opt)`。
f1/f2 是**分时相**、stride-4 的学生特征图（与先验网格对齐，尺寸不符会自动插值）。
优先用 forward hook 捕获内部特征，**不改模型类**：

```python
from utils.distillation import STUDENT_ADAPTERS


class MyStudentAdapter:
    name = "my_student"

    def student_dim(self, opt):
        return 32

    def features(self, model, im1, im2):
        probe = _NeckInputProbe(model.some_module)  # 见 utils/distillation.py
        try:
            output = model(im1, im2)
        finally:
            probe.remove()
        return output, probe.captured[0], probe.captured[1]


STUDENT_ADAPTERS["my_student"] = MyStudentAdapter
```

**2. 训练器里传适配器名**：`--student_adapter my_student`（或让 `get_distill_adapter`
的自动检测认识你的 opt 结构）。

## 现状速查

| 教师 | name | dim | 状态 |
|---|---|---|---|
| SAM ViT-H | `sam_vit_h` | 256 | ✅ 已验证 |
| SAM ViT-L | `sam_vit_l` | 256 | 未实测（同一代码路径） |
| SAM ViT-B | `sam_vit_b` | 256 | 未实测（同一代码路径） |
| DINOv3 ViT-L/16 (SAT-493M) | `dinov3_vitl16` | 1024 | ✅ 已验证（clcd_mini 25 对，MPS ~5.7 对/s） |

DINOv3 权重在 `dinov3_weight/`（HF transformers 格式目录，ViT-L/16 卫星预训练版），
不需要克隆官方 torch.hub repo；加载走 `transformers>=4.56`。训练时记得
`--teacher-dim 1024`。`--checkpoint` 对该教师传的是 HF 格式**目录**（可换成任何
同格式的 DINOv3 权重目录，归一化统计量自动从目录里的 preprocessor_config.json 读取）。

| 学生适配器 | name | dim | 状态 |
|---|---|---|---|
| BIT | `bit` | 32 | ✅ 已验证（clcd_mini 冒烟） |
| CDDGNet/ChangeRWKV | `cddgnet` | base_channels | 实验性（hook 捕获 neck 输入的 x1/y1） |

## 训练器接线参考（6 行）

```python
adapter = get_distill_adapter(opt)  # 无先验时 None
distiller = build_distiller(opt, logger=logger)  # 无先验时 None
if distiller is not None:
    distiller = distiller.to(opt.device)
optimizer = torch.optim.AdamW(
    list(model.parameters())
    + (list(distiller.parameters()) if distiller is not None else []),
    ...,
)
# 训练循环里:
output, f1, f2 = adapter.features(model, im1, im2)
d_loss = (distiller(f1, t1_prior) + distiller(f2, t2_prior)) / 2
```

注意：`--sam_prior_dir` 是 `--prior_dir` 的废弃别名，新实验一律用后者。
