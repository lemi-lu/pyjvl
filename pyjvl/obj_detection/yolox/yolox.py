'''
Copyright (C) 2022 JABIL

'''
from copy import deepcopy
from typing import Optional, Tuple, Union, Any, List

import torch
import torchmetrics
from torch import nn, Tensor
from torchmetrics.detection import MeanAveragePrecision

from pyjvl.core.data import DatasetInfo
from pyjvl.obj_detection.core.detection import Detection
from .backbones import YOLOX_BACKBONES
from .yolox_head import YOLOXHead
from ..core.metrics.missing_overkill import MissingOverkill
from ...core.registry import Registry


class YOLOX(Detection):
    backbones: Registry = YOLOX_BACKBONES

    def __init__(self, data_info: DatasetInfo = None,
                 backbone: Union[str, Tuple[nn.Module, List[str], List]] = "swsl_resnet18_fpn",
                 out_indices: Tuple[int] = (2, 3),
                 out_channel: int = 256,
                 last_maxpool: bool = True,
                 pretrained: Union[bool, str] = True,
                 feature_channels: int = 256,
                 conv_stacks: int = 2,
                 box_score_thresh: float = 0.01,
                 box_nms_thresh: float = 0.5,
                 box_detections_per_img: int = 100,
                 use_l1: bool = False,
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
                         learning_rate, optimizer, lr_scheduler, metrics)

        self.head = self.build_head()

    def build_head(self) -> nn.Module:
        head_kwargs = {"depthwise": self.hparams.depthwise,
                       "use_l1": self.hparams.use_l1,
                       "loss_iou_w": self.hparams.loss_iou_w,
                       "loss_cls_w": self.hparams.loss_cls_w,
                       "loss_obj_w": self.hparams.loss_obj_w,
                       "box_score_thresh": self.hparams.box_score_thresh,
                       "box_nms_thresh": self.hparams.box_nms_thresh,
                       "box_detections_per_img": self.hparams.box_detections_per_img}

        return YOLOXHead([self.hparams.out_channel] * len(self.feature_names),
                         self.num_classes,
                         feature_names=self.feature_names,
                         featmap_strides=self.feature_strides,
                         **head_kwargs)

    def to_target_format(self, images, targets):
        device = images.device
        num_imgs = len(images)
        max_num_anchors = max([len(target["boxes"]) for target in targets])

        yolo_targets = torch.zeros((num_imgs, max_num_anchors, 5), dtype=torch.float32, device=device)
        for i, target in enumerate(targets):
            for j, (box, label) in enumerate(zip(target['boxes'], target['labels'])):
                yolo_targets[i, j, 0] = self.label2idx[label]
                l, t, r, b = box
                x, y, w, h = (l + r) / 2, (t + b) / 2, r - l, b - t
                yolo_targets[i, j, 1] = x
                yolo_targets[i, j, 2] = y
                yolo_targets[i, j, 3] = w
                yolo_targets[i, j, 4] = h
        return yolo_targets

    def to_metric_format(self, images, targets):
        metric_targets = deepcopy(targets)
        for idx, target in enumerate(targets):
            labels = [self.label2idx[lbl] for lbl in target["labels"]]
            labels = torch.tensor(labels, dtype=torch.float32, device=images.device)
            metric_targets[idx]["labels"] = labels
        return metric_targets

    def forward(self, images, targets=None) -> Tensor:
        image_sizes = [images.shape[-2:]] * images.size(0)
        x = self.backbone(images)
        x = self.head(x, targets, image_sizes)
        return x

    def training_step(self, batch: Any, batch_idx: int) -> Any:
        images, targets = self._get_batch(batch)

        targets = self.to_target_format(images, targets)

        loss, iou_loss, conf_loss, cls_loss, l1_loss, num_fg = self.forward(images, targets)
        log_dict = {"iou_loss": iou_loss.item(),
                    "conf_loss": conf_loss.item(),
                    "cls_loss": cls_loss.item(),
                    "loss": loss.item()}
        self.log_dict(log_dict,
                      on_step=True,
                      on_epoch=True,
                      prog_bar=True,
                      batch_size=len(images))
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        images, targets = self._get_batch(batch)
        outs = self.forward(images)
        input_sizes = [images.shape[-2:]] * images.shape[0]
        outs = self.head.postprocess_detections(outs, input_sizes)

        targets = self.to_metric_format(images, targets)

        logs = {}
        for name, metric in self.val_metrics.items():
            if isinstance(metric, torchmetrics.metric.Metric):
                if isinstance(metric, MeanAveragePrecision) or isinstance(metric, MissingOverkill):
                    metric.update(outs, targets)
                else:
                    metric(outs, targets)
                    logs[name] = metric  # log the metric itself if it is of type Metric
            else:
                logs[name] = metric(outs, targets)

        self.log_dict(logs,
                      on_step=True,
                      on_epoch=True,
                      prog_bar=True,
                      batch_size=len(batch))

    def _get_batch(self, batch):
        if len(batch) >= 2 and isinstance(batch, list):
            images, targets = [], []
            for batch_i in batch:
                bx, by = batch_i
                images.append(bx)
                targets += by
            images = torch.cat(images, dim=0)
        else:
            images, targets = batch
        return images, targets

    def validation_epoch_end(self, outputs) -> None:
        for name, metric in self.val_metrics.items():
            if isinstance(metric, MeanAveragePrecision) or isinstance(metric, MissingOverkill):
                logs = metric.compute()
                self.log_dict(logs, on_epoch=True, prog_bar=True)
                metric.reset()

    def predict(self, x, img_sizes, box_tfm=None,
                box_score_thresh=None,
                box_nms_thresh=None,
                box_detections_per_img=None,
                **kwargs):
        x = x.to(self.device)
        outputs = self.forward(x)
        p = self.hparams
        input_sizes = [x.shape[-2:]] * x.shape[0]
        return YOLOX.post_process(outputs, input_sizes, img_sizes, self.labelset,
                                  box_tfm,
                                  box_score_thresh=box_score_thresh if box_score_thresh is not None else p.box_score_thresh,
                                  box_nms_thresh=box_nms_thresh if box_nms_thresh is not None else p.box_nms_thresh,
                                  box_detections_per_img=box_detections_per_img if box_detections_per_img is not None
                                  else p.box_detections_per_img)

    @classmethod
    def post_process(cls, outputs, input_sizes, image_sizes, classes,
                     box_tfm=None,
                     box_score_thresh=0.05,
                     box_nms_thresh=0.5,
                     box_detections_per_img=100,
                     **kwargs):
        outputs = YOLOXHead.post_process(outputs, input_sizes,
                                         box_score_thresh,
                                         box_nms_thresh,
                                         box_detections_per_img)

        keys = ['boxes', 'labels', 'scores']
        outputs = [[op[k].cpu().numpy() for k in keys] for op in outputs]
        results = super().post_process(outputs, input_sizes, image_sizes, classes, box_tfm, **kwargs)
        return results
