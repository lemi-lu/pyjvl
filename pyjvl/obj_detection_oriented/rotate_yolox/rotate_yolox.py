'''
Copyright (C) 2022 JABIL

'''
from typing import Optional, Union, Tuple, List

import torch
from torch import nn
import math

from pyjvl.core.data import DatasetInfo
from pyjvl.core.registry import Registry

from .backbones import ROTATE_YOLOX_BACKBONES
from .rot_yolox_head import RotateYOLOXHead
from ..base.rot_det_head import RotateDetectionHead
from ..base.rot_detection import RotateDetection


class RotateYOLOX(RotateDetection):
    backbones: Registry = ROTATE_YOLOX_BACKBONES

    def __init__(self, data_info: DatasetInfo = None,
                 backbone: Union[str, Tuple[nn.Module, List[str], List]] = "swsl_resnet18_fpn",
                 out_indices: Tuple[int] = (2, 3),
                 out_channel: int = 256,
                 last_maxpool: bool = True,
                 pretrained: Union[bool, str] = True,
                 clockwise: bool = False,
                 feature_channels: int = 256,
                 conv_stacks: int = 2,
                 act: str = "lrelu",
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
            'clockwise': clockwise,
            'feature_channels': feature_channels,
            'conv_stacks': conv_stacks,
            'act': act,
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

        super().__init__(data_info, backbone, out_indices, out_channel, last_maxpool,
                         pretrained,
                         clockwise,
                         learning_rate, optimizer, lr_scheduler, metrics)

    def build_head(self) -> RotateDetectionHead:
        head_kwargs = {"depthwise": self.hparams.depthwise,
                       "act": self.hparams.act,
                       "use_l1": self.hparams.use_l1,
                       "conv_stacks": self.hparams.conv_stacks,
                       "loss_iou_w": self.hparams.loss_iou_w,
                       "loss_cls_w": self.hparams.loss_cls_w,
                       "loss_obj_w": self.hparams.loss_obj_w,
                       "box_score_thresh": self.hparams.box_score_thresh,
                       "box_nms_thresh": self.hparams.box_nms_thresh,
                       "box_detections_per_img": self.hparams.box_detections_per_img}

        return RotateYOLOXHead([self.hparams.out_channel] * len(self.feature_names),
                               self.num_classes,
                               feature_names=self.feature_names,
                               featmap_strides=self.feature_strides,
                               **head_kwargs)

    def to_target_format(self, images, targets):
        device = images.device
        num_imgs = len(images)
        max_num_anchors = max([len(target["rot_boxes"]) for target in targets])

        yolo_targets = torch.zeros((num_imgs, max_num_anchors, 6), dtype=torch.float32, device=device)
        for i, target in enumerate(targets):
            for j, (box, label) in enumerate(zip(target['rot_boxes'], target['labels'])):
                yolo_targets[i, j, 0] = self.label2idx[label]
                x, y, w, h, r = box
                r = math.radians(r)
                if not self.clockwise:
                    r = -r
                yolo_targets[i, j, 1] = x
                yolo_targets[i, j, 2] = y
                yolo_targets[i, j, 3] = w
                yolo_targets[i, j, 4] = h
                yolo_targets[i, j, 5] = r
        return yolo_targets


