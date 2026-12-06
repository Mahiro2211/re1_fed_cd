# AnyChange 批量预计算 embedding + 缓存复用 的完整示例
# 运行: cd <repo根目录> && MPLBACKEND=Agg python analysis/anychange_cached_demo.py
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
from torchvision.ops.boxes import batched_nms
from skimage.io import imread

from torchange.models.segment_any_change import AnyChange, show_change_masks
from torchange.models.segment_any_change.viz import show_mask_data
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / 'sam_vit_h_4b8939.pth'
CACHE_DIR = ROOT / 'emb_cache'
CACHE_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 构建 2 对图像
# pair A: 官方示例图（真实变化对）
# pair B: 反向对（t2 -> t1，变化方向相反），仅为演示批量流程
img1 = imread(ROOT / 'demo_images/t1_img.png')
img2 = imread(ROOT / 'demo_images/t2_img.png')
pairs = {
    'demo_pair':    (img1, img2),
    'demo_pair_rev': (img2, img1),
}

# ---------------------------------------------------------------- 初始化模型（和 notebook 相同的超参）
m = AnyChange('vit_h', sam_checkpoint=str(CKPT))
m.make_mask_generator(points_per_side=32, stability_score_thresh=0.95)
m.set_hyperparameters(change_confidence_threshold=145, use_normalized_feature=True, bitemporal_match=True)

# ================================================================ 阶段 1: 批量预计算 embedding 并存盘
print('=== Stage 1: batch precompute embeddings ===')
for name, (im1, im2) in pairs.items():
    t0 = time.time()
    d1, d2 = m.extract_image_embedding(im1, im2)          # 贵: vit_h encoder, 每图一次
    t_enc = time.time() - t0

    ih, iw = m.maskgen.predictor.input_size                # (1024, 1024)
    oh, ow = d1['original_size']                           # 原图尺寸
    save_file(
        {
            't1': d1['image_embedding'].cpu().contiguous(),  # [1,256,64,64]
            't2': d2['image_embedding'].cpu().contiguous(),
            'original_size': torch.tensor([oh, ow]),
            'input_size': torch.tensor([ih, iw]),
        },
        CACHE_DIR / f'{name}.safetensors',
    )
    print(f'  {name}: encoder {t_enc:.1f}s -> {name}.safetensors')

# ================================================================ 阶段 2: 从缓存加载, 跳过 encoder 推理
print('=== Stage 2: cached inference (no encoder) ===')
m.clear_cached_embedding()                                 # 清掉 stage 1 留下的状态
name = 'demo_pair'
im1, im2 = pairs[name]

t0 = time.time()
m.load_cached_embedding(str(CACHE_DIR / f'{name}.safetensors'))
data = m.proposal(im1, im2)                                # embed_data 非空 -> 不再过 encoder
changemasks_cached = m.bitemporal_match(**data)

# 复刻 forward() 的后处理 (base.py L99-111): NMS + top-1000 截断
keep = batched_nms(
    changemasks_cached['boxes'].float(), changemasks_cached['iou_preds'],
    torch.zeros_like(changemasks_cached['boxes'][:, 0]),
    iou_threshold=m.maskgen.box_nms_thresh,
)
changemasks_cached.filter(keep)
if len(changemasks_cached['rles']) > 1000:
    scores = changemasks_cached['change_confidence']
    sorted_scores, _ = torch.sort(scores, descending=True, stable=True)
    changemasks_cached.filter(scores > sorted_scores[1000])
print(f'  proposal+match from cache: {time.time() - t0:.1f}s, {len(changemasks_cached["rles"])} change masks')

# ================================================================ 阶段 3: 正确性比对 (不经缓存的 forward)
print('=== Stage 3: verify against uncached forward ===')
m.clear_cached_embedding()
t0 = time.time()
changemasks_ref, t1_md, t2_md = m.forward(im1, im2)        # 内部: extract + proposal + match
print(f'  uncached forward: {time.time() - t0:.1f}s, {len(changemasks_ref["rles"])} change masks')

n_c, n_r = len(changemasks_cached['rles']), len(changemasks_ref['rles'])
assert n_c == n_r, f'mask count mismatch: {n_c} vs {n_r}'
assert torch.allclose(changemasks_cached['change_confidence'], changemasks_ref['change_confidence'], rtol=1e-5)
print(f'  MATCH: cached == uncached ({n_r} masks, conf sum={changemasks_ref["change_confidence"].sum():.3f})')

# ================================================================ 阶段 4: 可视化
print('=== Stage 4: save figures ===')
fig, axes = show_change_masks(im1, im2, changemasks_ref)
fig.savefig(ROOT / 'analysis/anychange_cached_demo_result.png', dpi=150, bbox_inches='tight')

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 7))  # noqa: F821  (plt imported below)
axes2[0].imshow(im1); axes2[0].set_title('t1 instance masks')
show_mask_data(t1_md, ax=axes2[0])
axes2[1].imshow(im2); axes2[1].set_title('t2 instance masks')
show_mask_data(t2_md, ax=axes2[1])
fig2.savefig(ROOT / 'analysis/anychange_cached_demo_masks.png', dpi=150, bbox_inches='tight')
print('  saved analysis/anychange_cached_demo_result.png & anychange_cached_demo_masks.png')
