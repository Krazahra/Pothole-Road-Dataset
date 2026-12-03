COMBINATIONS = [
    ("K1", "ResNet-50", "FPN"),
    ("K2", "ResNet-50", "BiFPN"),
    ("K3", "ResNet-50", "AFPN"),
    ("K4", "Swin-T", "FPN"),
    ("K5", "Swin-T", "BiFPN"),
    ("K6", "Swin-T", "AFPN"),
    ("K7", "MobileViT-S", "FPN"),
    ("K8", "MobileViT-S", "BiFPN"),
    ("K9", "MobileViT-S", "AFPN"),
]

COCO_PRETRAINED_URLS = {
    "K1": "https://download.openmmlab.com/mmdetection/v2.0/mask_rcnn/mask_rcnn_r50_fpn_mstrain-poly_3x_coco/mask_rcnn_r50_fpn_mstrain-poly_3x_coco_20210524_201154-21b550bb.pth",
    "K4": "https://download.openmmlab.com/mmdetection/v2.0/swin/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco_20210906_131725-bacf6f7b.pth",
    "K1-R101": "https://download.openmmlab.com/mmdetection/v2.0/mask_rcnn/mask_rcnn_r101_fpn_mstrain-poly_3x_coco/mask_rcnn_r101_fpn_mstrain-poly_3x_coco_20210524_200244-5675c317.pth",
}


def get_backbone_and_neck(backbone_name: str, neck_name: str, pretrained: bool = True):
    if backbone_name == "ResNet-50":
        backbone_cfg = dict(
            type="ResNet",
            depth=50,
            num_stages=4,
            out_indices=(0, 1, 2, 3),
            frozen_stages=1,
            norm_cfg=dict(type="BN", requires_grad=True),
            norm_eval=True,
            style="pytorch",
            init_cfg=dict(type="Pretrained", checkpoint="torchvision://resnet50") if pretrained else None,
        )
        in_channels = [256, 512, 1024, 2048]
    elif backbone_name == "ResNet-101":
        backbone_cfg = dict(
            type="ResNet",
            depth=101,
            num_stages=4,
            out_indices=(0, 1, 2, 3),
            frozen_stages=1,
            norm_cfg=dict(type="BN", requires_grad=True),
            norm_eval=True,
            style="pytorch",
            init_cfg=dict(type="Pretrained", checkpoint="torchvision://resnet101") if pretrained else None,
        )
        in_channels = [256, 512, 1024, 2048]
    elif backbone_name == "Swin-T":
        backbone_cfg = dict(
            type="SwinTransformer",
            embed_dims=96,
            depths=[2, 2, 6, 2],
            num_heads=[3, 6, 12, 24],
            window_size=7,
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.2,
            patch_norm=True,
            out_indices=(0, 1, 2, 3),
            with_cp=False,
            convert_weights=True,
            init_cfg=(
                dict(
                    type="Pretrained",
                    checkpoint="https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth",
                )
                if pretrained
                else None
            ),
        )
        in_channels = [96, 192, 384, 768]
    elif backbone_name == "MobileViT-S":
        import timm

        backbone_cfg = dict(
            type="MobileViTBackbone",
            model_name="mobilevit_s",
            out_indices=(1, 2, 3, 4),
            pretrained=pretrained,
            frozen_stages=-1,
        )
        tmp = timm.create_model("mobilevit_s", pretrained=False, features_only=True, out_indices=(1, 2, 3, 4))
        in_channels = list(tmp.feature_info.channels())
        del tmp
    else:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    if neck_name == "FPN":
        neck_cfg = dict(type="FPN", in_channels=in_channels, out_channels=256, num_outs=4)
    elif neck_name == "BiFPN":
        neck_cfg = dict(type="BiFPN", in_channels=in_channels, out_channels=256, num_outs=4, num_layers=2)
    elif neck_name == "AFPN":
        neck_cfg = dict(type="AFPN", in_channels=in_channels, out_channels=256, num_outs=4)
    else:
        raise ValueError(f"Unknown neck: {neck_name}")

    return backbone_cfg, neck_cfg
