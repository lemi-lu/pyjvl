'''
Copyright (C) 2022 JABIL

'''
import torch
from torch import nn

from pyjvl.obj_detection.yolox import YOLOX
from .backbones import REPPOINTS_BACKBONES
from .pointsx_head import PointsXHead
from ...core.registry import Registry


def _reparam_grouped_deform_conv(grouped_deform_conv, device):
    pretrained_kernels = grouped_deform_conv.weight
    weight_shape = pretrained_kernels.shape
    in_channels, _, ksize, ksize = weight_shape
    deform_conv = grouped_deform_conv.__class__(in_channels, in_channels, ksize, padding=int(ksize - 1) // 2, groups=1)
    new_weight = torch.zeros_like(deform_conv.weight)

    for i in range(new_weight.shape[0]):
        new_weight[i, i, :, :] = pretrained_kernels[i, 0, :, :]
    deform_conv.bias = nn.Parameter(grouped_deform_conv.bias)
    deform_conv.weight = nn.Parameter(new_weight)

    deform_conv.bias.requires_grad_(False)
    deform_conv.weight.requires_grad_(False)
    return deform_conv.to(device).eval()


class PointsX(YOLOX):
    backbones: Registry = REPPOINTS_BACKBONES

    def build_head(self) -> nn.Module:
        head_kwargs = {
            "feature_channels": self.hparams.feature_channels,
            "conv_stacks": self.hparams.conv_stacks,
            "depthwise": self.hparams.depthwise,
            "use_l1": self.hparams.use_l1,
            "loss_iou_w": self.hparams.loss_iou_w,
            "loss_cls_w": self.hparams.loss_cls_w,
            "loss_obj_w": self.hparams.loss_obj_w,
            "box_score_thresh": self.hparams.box_score_thresh,
            "box_nms_thresh": self.hparams.box_nms_thresh,
            "box_detections_per_img": self.hparams.box_detections_per_img}

        return PointsXHead([self.hparams.out_channel] * len(self.feature_names),
                           self.num_classes,
                           feature_names=self.feature_names,
                           featmap_strides=self.feature_strides,
                           **head_kwargs)

    def reparameterization(self):
        self.head.refine_inits = nn.ModuleList(
            [_reparam_grouped_deform_conv(c, self.device) for c in self.head.refine_inits])
        self.head.cls_inits = nn.ModuleList(
            [_reparam_grouped_deform_conv(c, self.device) for c in self.head.cls_inits])
