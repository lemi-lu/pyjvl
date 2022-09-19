'''
Copyright (C) 2022 JABIL

'''

from torch import nn

from pyjvl.obj_detection.yolox import YOLOX
from .backbones import REPPOINTS_BACKBONES
from .pointsx_head import PointsXHead
from ...core.registry import Registry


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
