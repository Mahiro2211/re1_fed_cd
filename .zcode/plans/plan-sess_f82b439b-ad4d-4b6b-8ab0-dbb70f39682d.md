## Context

当前 SAM 先验蒸馏的接线与学生模型 BIT 焊死：`feature_projector` 建在 `BASE_Transformer.__init__` 里、训练器硬编码 `model.feature_projector` 和 `return_features=True`、预计算脚本是 SAM 专属。换教师模型（如 DINOv2）或换学生模型（CDDGNet/ChangeRWKV）都要动模型类内部，无从下手。

目标：**换教师 = 加一个文件+改一个参数；接新学生 = 写一个小适配器**。探索确认：CDDGNet 的 `diff1`（stride-4、32ch）与 BIT 的 s4 特征同构，接缝可复用；先验文件格式（`{stem}.safetensors`, t1/t2）本身已是教师无关的，保持不变——**服务器上已算的先验继续有效**。

## 设计：三个解耦件

```
教师侧  teachers/ 注册表（spec: feature_dim + build_encoder）
学生侧  utils/distillation.py 学生适配器注册表（BIT / CDDGNet）
桥梁    losses/distill.py: PriorDistiller 拥有 projector（从 BIT 类中移除）
```

## 改动清单

### 1. 新建 `teachers/` 包（教师注册表）
- `teachers/__init__.py`：`TeacherSpec(name, feature_dim, checkpoint, build_encoder)` + `TEACHERS` dict + `get_teacher(name)`；文档化先验文件格式契约
- `teachers/sam.py`：`sam_vit_h/vit_l/vit_b` 三个条目，复用 torchange 的 `sam_model_registry + SamPredictor`（**lazy import**，不装 torchange 时 import teachers 包不炸）
- 换新教师 = 加一个 py 文件往 dict 里添一条

### 2. `analysis/precompute_sam_priors.py` → 泛化
- 改用 `get_teacher(args.teacher)`；新参数 `--teacher`（默认 `sam_vit_h`），旧的 `--model_type sam_*` 值映射兼容
- 保留旧文件名作为薄转发（服务器上已有命令不炸）
- tqdm、断点续跑、fp16 存储全部不动

### 3. `losses/distill.py`：蒸馏器拥有 projector
- `SamPriorDistillLoss` → 重命名 `PriorCosineDistillLoss`（保留旧名别名）
- 新增 `PriorDistiller(nn.Module)`：内部持有 `projector = Linear(student_dim→teacher_dim)+GELU`，`forward(feat, prior)` = 投影+尺寸插值+逐位置余弦（现逻辑平移进来）
- 教师无关：只认"学生特征图 + 先验张量"

### 4. `models/bit_cd.py`：拔掉学生类里的教师逻辑
- 删除 `teacher_distill/teacher_dim` 参数、`feature_projector` 及其初始化块
- `forward(..., return_features=True)` **保留**（BIT 适配器用它，一次前向带出特征）
- 该文件的改动仅此一处，模型类不再知道"教师"概念

### 5. 新建 `utils/distillation.py`（学生适配器 + 组装胶水）
- `STUDENT_ADAPTERS` 注册表，统一契约：`features(model, im1, im2) -> (output, f1, f2, student_dim)`
  - `bit`：调 `return_features=True`，dim=32
  - `cddgnet`：forward-hook 捕获 siamese 特征（实现时对照 `CDDGNet/models/main_model.py` 和 `neck/FPN.py` 确认挂载点；dim=`opt.base_channels`）——标记为实验性，冒烟验证后交付
- `build_distiller(opt, adapter_name) -> PriorDistiller | None`（prior_dir 未设 → None）
- 换/接学生 = 在注册表加一个条目，不动模型类

### 6. 两个 BIT 集中式训练器改接线
- `BIT/centralized_teacher_train.py`、`BIT/centralized_ibn_train.py`：删掉硬编码的 `teacher_distill=`/`model.feature_projector` 接线，换成 `adapter + build_distiller + distiller(feat, prior)` 三行
- **CLI 兼容**：新参数 `--prior_dir`（正名）+ `--teacher`（默认 sam_vit_h，用于校验和命名）；`--sam_prior_dir` 保留为别名（使用时打 deprecation 提示）；`--distill-weight`/`--teacher-dim` 不变
- **注意**：distiller 是新 nn.Module，其参数要并入 optimizer 参数组（现在 `model.parameters()` 只有学生）
- 若 `CDDGNet/` 下存在同名集中式训练器，同样接上；没有则只在文档给出接线示例

### 7. 新建 `teachers/README.md`
两份操作指南：「换教师三步」（写 spec → `--teacher 新名字` → 重算先验）、「接学生两步」（写 adapter → 训练器传 adapter 名），回应"无从下手"

## 兼容性保证

- `--sam_prior_dir` 旧名可用（服务器命令不改也能跑，只是打提示）
- 先验文件格式零变化（服务器已算的 NJDS/LEVIR/WHU 先验不用重算）
- `SamPriorDistillLoss` 旧类名别名可用
- 联邦训练器本次不动（它们本来就没接蒸馏，接缝就位后加是几行的事）

## 验证

1. **本地 clcd_mini 冒烟**（CPU 2 epochs）：`centralized_teacher_train.py --prior_dir emb_cache/clcd_mini_train` → distill loss ≈1.0 起步并下降；再用 `--sam_prior_dir` 旧名跑 → 行为一致 + 出现 deprecation 提示
2. **无先验路径**：不带 prior 参数跑 1 epoch → 与重构前普通训练一致（回归）
3. **适配器单元验证**：BIT 返回 [B,32,64,64]；CDDGNet 适配器用合成 batch 冒烟（默认 resnet18 骨干，CPU 可跑）
4. **预计算回归**：`--teacher sam_vit_h` 重算 clcd_mini 一个文件，与 `emb_cache/clcd_mini_train` 现有文件张量对比一致
5. 全部通过后给服务器同步指引：pull 代码 → 先验**不用重算** → 训练命令不变（别名兼容）