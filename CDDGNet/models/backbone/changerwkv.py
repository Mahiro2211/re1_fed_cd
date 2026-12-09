import torch
import torch.nn as nn

from CDDGNet.models.backbone.VRWKV import VRWKV_encoder, ConvNormAct


class SiameseVRWKV(nn.Module):
    """VRWKV encoder wrapped to match the SiameseWaveletResNet18 contract.

    forward(x, y) returns (x1, x2, x3, x4, y1, y2, y3, y4). Both inputs are
    stacked along the batch axis and encoded jointly, exactly like the
    reference ChangeRWKV, then split back per branch. The VRWKV stages run at
    strides (2, 4, 8, 16) with their own embed dims, so per-level 1x1 lateral
    adapters map them onto the (base_channels * 2**i) progression expected by
    FPNNeck; the neck itself interpolates over the stride difference.

    The wkv kernel limits the sequence length, T <= 1024, and attention runs
    at stage3, T = (H/8) * (W/8), so inputs must be no larger than 256x256.
    """

    SIZE_CONFIG = {
        "tiny": {
            "depths": [2, 2, 4, 2],
            "embed_dims": [32, 48, 96, 160],
            "exp_ratios": [2.0, 2.5, 3.0, 3.5],
        },
        "small": {
            "depths": [3, 3, 6, 3],
            "embed_dims": [32, 64, 128, 192],
            "exp_ratios": [2.0, 2.5, 3.0, 4.0],
        },
        "base": {
            "depths": [3, 3, 6, 3],
            "embed_dims": [48, 72, 144, 240],
            "exp_ratios": [2.0, 2.5, 4.0, 4.0],
        },
    }
    WKV_T_MAX = 1024

    def __init__(self, size="small", base_channels=32, img_size=256, drop_path=0.05):
        super().__init__()
        if size not in self.SIZE_CONFIG:
            raise ValueError("size must be one of {}".format(tuple(self.SIZE_CONFIG)))
        if base_channels <= 0:
            raise ValueError("base_channels must be greater than zero")
        self.size = size
        config = self.SIZE_CONFIG[size]
        self.embed_dims = list(config["embed_dims"])
        self.encoder = VRWKV_encoder(
            img_size=img_size,
            depths=config["depths"],
            embed_dims=self.embed_dims,
            exp_ratios=config["exp_ratios"],
            drop_path=drop_path,
        )
        self.adapters = nn.ModuleList(
            ConvNormAct(dim_in, base_channels * 2**level, kernel_size=1)
            for level, dim_in in enumerate(self.embed_dims)
        )

    def forward(self, x, y):
        height, width = x.shape[-2:]
        if (height // 8) * (width // 8) > self.WKV_T_MAX:
            raise ValueError(
                "VRWKV attention needs (H/8)*(W/8) <= {}, got {}x{}".format(
                    self.WKV_T_MAX, height, width
                )
            )
        x = x.contiguous()
        y = y.contiguous()
        stacked = self.encoder.forward_features(torch.cat((x, y), dim=0))
        batch = x.shape[0]
        branch_a = []
        branch_b = []
        # forward_features returns (stage4, stage3, stage2, stage1); adapters
        # are ordered level1..level4, so walk the features in reverse.
        for feature, adapter in zip(reversed(stacked), self.adapters):
            branch_a.append(adapter(feature[:batch]))
            branch_b.append(adapter(feature[batch:]))
        return (
            branch_a[0],
            branch_a[1],
            branch_a[2],
            branch_a[3],
            branch_b[0],
            branch_b[1],
            branch_b[2],
            branch_b[3],
        )
