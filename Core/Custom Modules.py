import torch
import torch.nn as nn
import torch.nn.functional as F
from mmdet.registry import MODELS
from mmengine.model import BaseModule


@MODELS.register_module()
class MobileViTBackbone(BaseModule):
    """MobileViT backbone wrapper for MMDetection 3.x via timm."""

    ARCH_SETTINGS = {
        "mobilevit_s": {"out_channels": [64, 96, 128, 160, 640], "strides": [2, 4, 8, 16, 32]},
        "mobilevit_xs": {"out_channels": [32, 48, 64, 80, 320], "strides": [2, 4, 8, 16, 32]},
        "mobilevit_xxs": {"out_channels": [16, 24, 48, 64, 320], "strides": [2, 4, 8, 16, 32]},
    }

    def __init__(
        self,
        model_name="mobilevit_s",
        out_indices=(1, 2, 3, 4),
        pretrained=True,
        frozen_stages=-1,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        import timm

        if model_name not in self.ARCH_SETTINGS:
            raise ValueError(f"Unsupported model_name: {model_name}")

        self.model_name = model_name
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
        )
        self.out_channels = list(self.model.feature_info.channels())
        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages < 0:
            return
        for i, stage in enumerate(self.model.feature_info):
            if i <= self.frozen_stages:
                for name, param in self.model.named_parameters():
                    if stage["module"] in name:
                        param.requires_grad = False

    def forward(self, x):
        return tuple(self.model(x))

    def train(self, mode=True):
        super().train(mode)
        self._freeze_stages()


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class BiFPNLayer(nn.Module):
    def __init__(self, num_levels, out_channels, epsilon=1e-4):
        super().__init__()
        self.num_levels = num_levels
        self.epsilon = epsilon
        self.w_td = nn.ParameterList([nn.Parameter(torch.ones(2)) for _ in range(num_levels - 1)])
        self.w_bu = nn.ParameterList(
            [nn.Parameter(torch.ones(3)) for _ in range(num_levels - 2)] + [nn.Parameter(torch.ones(2))]
        )
        self.relu = nn.ReLU()
        self.td_convs = nn.ModuleList(
            [DepthwiseSeparableConv(out_channels, out_channels) for _ in range(num_levels - 1)]
        )
        self.bu_convs = nn.ModuleList(
            [DepthwiseSeparableConv(out_channels, out_channels) for _ in range(num_levels - 1)]
        )

    def _weighted_add(self, features, weights):
        w = self.relu(weights)
        w = w / (w.sum() + self.epsilon)
        return sum(wi * fi for wi, fi in zip(w, features))

    def forward(self, features):
        n = self.num_levels
        td = [None] * n
        td[n - 1] = features[n - 1]
        for i in range(n - 2, -1, -1):
            up = F.interpolate(td[i + 1], size=features[i].shape[-2:], mode="nearest")
            td[i] = self.td_convs[n - 2 - i](self._weighted_add([features[i], up], self.w_td[n - 2 - i]))

        out = [None] * n
        out[0] = td[0]
        for i in range(1, n):
            down = F.max_pool2d(out[i - 1], kernel_size=3, stride=2, padding=1)
            if i < n - 1:
                out[i] = self.bu_convs[i - 1](self._weighted_add([features[i], td[i], down], self.w_bu[i - 1]))
            else:
                out[i] = self.bu_convs[i - 1](self._weighted_add([td[i], down], self.w_bu[i - 1]))
        return out


@MODELS.register_module()
class BiFPN(BaseModule):
    """Weighted Bi-directional Feature Pyramid Network (Tan et al., CVPR 2020)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        num_outs,
        num_layers=2,
        start_level=0,
        end_level=-1,
        init_cfg=dict(type="Xavier", layer="Conv2d", distribution="uniform"),
    ):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.num_layers = num_layers
        self.start_level = start_level
        self.end_level = self.num_ins if end_level == -1 else end_level

        used_levels = self.end_level - self.start_level
        if used_levels != num_outs:
            raise ValueError(f"num_outs ({num_outs}) must match used levels ({used_levels})")

        self.lateral_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels[i], out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for i in range(self.start_level, self.end_level)
            ]
        )
        self.bifpn_layers = nn.ModuleList([BiFPNLayer(num_outs, out_channels) for _ in range(num_layers)])

    def forward(self, inputs):
        laterals = [self.lateral_convs[i](inputs[i + self.start_level]) for i in range(self.num_outs)]
        features = laterals
        for layer in self.bifpn_layers:
            features = layer(features)
        return tuple(features)


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class AdaptiveSpatialFusion(nn.Module):
    def __init__(self, channels, num_inputs):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(channels * num_inputs, num_inputs, 1, bias=False),
            nn.BatchNorm2d(num_inputs),
            nn.Sigmoid(),
        )
        self.num_inputs = num_inputs

    def forward(self, feature_list):
        concat = torch.cat(feature_list, dim=1)
        weights = self.attn(concat)
        return sum(weights[:, i : i + 1, :, :] * feature_list[i] for i in range(self.num_inputs))


class AFPNStage(nn.Module):
    def __init__(self, channels, num_fused, add_level_channels):
        super().__init__()
        self.proj = BasicBlock(add_level_channels, channels)
        self.asf = AdaptiveSpatialFusion(channels, num_fused + 1)
        self.out_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, fused_feat, new_level_feat, target_size):
        fused_up = F.interpolate(fused_feat, size=target_size, mode="bilinear", align_corners=False)
        new_proj = self.proj(new_level_feat)
        new_up = F.interpolate(new_proj, size=target_size, mode="bilinear", align_corners=False)
        return self.out_conv(self.asf([fused_up, new_up]))


@MODELS.register_module()
class AFPN(BaseModule):
    """Asymptotic Feature Pyramid Network (Yang et al., 2023)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        num_outs,
        start_level=0,
        end_level=-1,
        init_cfg=dict(type="Xavier", layer="Conv2d", distribution="uniform"),
    ):
        super().__init__(init_cfg=init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_ins = len(in_channels)
        self.num_outs = num_outs
        self.start_level = start_level
        self.end_level = self.num_ins if end_level == -1 else end_level

        used_levels = self.end_level - self.start_level
        if used_levels != num_outs:
            raise ValueError(f"num_outs ({num_outs}) must match used levels ({used_levels})")

        self.lateral_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_channels[i], out_channels, 1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for i in range(self.start_level, self.end_level)
            ]
        )
        self.stages = nn.ModuleList(
            [AFPNStage(channels=out_channels, num_fused=1, add_level_channels=out_channels) for _ in range(1, num_outs)]
        )
        self.init_asf = AdaptiveSpatialFusion(out_channels, 2)
        self.init_conv = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.out_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for _ in range(num_outs)
            ]
        )

    def forward(self, inputs):
        laterals = [self.lateral_convs[i](inputs[i + self.start_level]) for i in range(self.num_outs)]
        base_size = laterals[0].shape[-2:]

        l1_up = F.interpolate(laterals[1], size=base_size, mode="bilinear", align_corners=False)
        fused = self.init_conv(self.init_asf([laterals[0], l1_up]))
        fused_feats = [fused]

        for i, stage in enumerate(self.stages):
            next_idx = min(i + 2, self.num_outs - 1)
            fused = stage(fused, laterals[next_idx], base_size)
            fused_feats.append(fused)

        outs = []
        final_fused = fused_feats[-1]
        for i in range(self.num_outs):
            target_size = laterals[i].shape[-2:]
            feat = (
                F.interpolate(final_fused, size=target_size, mode="bilinear", align_corners=False)
                if final_fused.shape[-2:] != target_size
                else final_fused
            )
            outs.append(self.out_convs[i](feat + laterals[i]))
        return tuple(outs)
