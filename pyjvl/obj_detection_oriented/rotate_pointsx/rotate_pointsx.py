'''
Copyright (C) 2022 JABIL

'''
from typing import Optional, Union, Tuple, List

from torch import nn

from pyjvl.core.data import DatasetInfo
from pyjvl.core.registry import Registry
from pyjvl.obj_detection_oriented.rotate_yolox import RotateYOLOX
from .backbones import ROTATE_POINTSX_BACKBONES
from .rot_pointsx_head import RotatePointsXHead


class RotatePointsX(RotateYOLOX):
    backbones: Registry = ROTATE_POINTSX_BACKBONES

    def __init__(self, data_info: DatasetInfo = None,
                 backbone: Union[str, Tuple[nn.Module, List[str], List]] = "swsl_resnet18_fpn",
                 out_indices: Tuple[int] = (2, 3),
                 out_channel: int = 256,
                 last_maxpool: bool = True,
                 pretrained: Union[bool, str] = True,
                 feature_channels: int = 256,
                 conv_stacks: int = 2,
                 clockwise: bool = False,
                 act: str = "lrelu",
                 num_points: int = 9,
                 box_score_thresh: float = 0.3,
                 box_nms_thresh: float = 0.5,
                 box_detections_per_img: int = 100,
                 use_l1: bool = True,
                 depthwise: bool = False,
                 loss_iou_w: float = 5.0,
                 loss_cls_w: float = 1.0,
                 loss_obj_w: float = 1.0,
                 optimizer="AdamW",
                 lr_scheduler=None,
                 metrics=None,
                 learning_rate: Optional[float] = None):

        self.hparams.update({
            'data_info': data_info,
            'backbone': backbone,
            'out_indices': out_indices,
            'out_channel': out_channel,
            'last_maxpool': last_maxpool,
            'pretrained': pretrained,
            'feature_channels': feature_channels,
            'conv_stacks': conv_stacks,
            'clockwise': clockwise,
            'act': act,
            'num_points': num_points,
            'box_score_thresh': box_score_thresh,
            'box_nms_thresh': box_nms_thresh,
            'box_detections_per_img': box_detections_per_img,
            'use_l1': use_l1,
            'depthwise': depthwise,
            'loss_iou_w': loss_iou_w,
            'loss_cls_w': loss_cls_w,
            'loss_obj_w': loss_obj_w,
            'optimizer': optimizer,
            'lr_scheduler': lr_scheduler,
            'metrics': metrics,
            'learning_rate': learning_rate,
            })

        super().__init__(data_info, backbone, out_indices, out_channel, last_maxpool, pretrained, clockwise, feature_channels,
                         conv_stacks, act, box_score_thresh, box_nms_thresh, box_detections_per_img, use_l1, depthwise,
                         loss_iou_w, loss_cls_w, loss_obj_w, optimizer, lr_scheduler, metrics, learning_rate)

    def build_head(self):
        head_kwargs = {
            "feature_channels": self.hparams.feature_channels,
            "num_points": self.hparams.num_points,
            "conv_stacks": self.hparams.conv_stacks,
            "act": self.hparams.act,
            "depthwise": self.hparams.depthwise,
            "use_l1": self.hparams.use_l1,
            "loss_iou_w": self.hparams.loss_iou_w,
            "loss_cls_w": self.hparams.loss_cls_w,
            "loss_obj_w": self.hparams.loss_obj_w,
            "box_score_thresh": self.hparams.box_score_thresh,
            "box_nms_thresh": self.hparams.box_nms_thresh,
            "box_detections_per_img": self.hparams.box_detections_per_img}

        return RotatePointsXHead([self.hparams.out_channel] * len(self.feature_names),
                                 self.num_classes,
                                 feature_names=self.feature_names,
                                 featmap_strides=self.feature_strides,
                                 **head_kwargs)
