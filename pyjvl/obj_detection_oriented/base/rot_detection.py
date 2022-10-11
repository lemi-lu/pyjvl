'''
Copyright (C) 2022 JABIL

'''
import math
from abc import abstractmethod
from copy import deepcopy
from typing import Union, Callable, Tuple, List, Any, Dict

import torch
import torchmetrics
from torch import nn
from torch.utils.data import DataLoader

from pyjvl.core.data import DatasetInfo
from pyjvl.core.data import ObjDetectionOrientedDataset
from pyjvl.core.model import GeneralModel
from pyjvl.core.utilities import tqdm
from .metrics import MeanAveragePrecision
from ..base.rot_det_head import RotateDetectionHead


class RotateDetection(GeneralModel):

    def __init__(self,
                 data_info: DatasetInfo,
                 backbone: Union[str, Tuple[nn.Module, List[str], List]] = "swsl_resnet18",
                 out_indices: Tuple[int] = (1, 2, 3),
                 out_channel: int = 256,
                 last_maxpool: bool = True,
                 pretrained: Union[bool, str] = True,
                 clockwise: bool = False,
                 learning_rate: float = None,
                 optimizer: str = "Adam",
                 lr_scheduler: Union[str, Callable] = None,
                 metrics=None,
                 ):
        if metrics is None:
            metrics = MeanAveragePrecision()

        super().__init__(learning_rate, optimizer, lr_scheduler, metrics)
        self.labelset = data_info.labelset
        self.multi_label = data_info.multi_label
        self.clockwise = clockwise
        self.num_classes = len(self.labelset)
        self.label2idx = {lbl: idx for idx, lbl in enumerate(self.labelset)}

        if isinstance(backbone, tuple):
            (backbone,
             feature_names,
             feature_strides) = backbone
        else:
            (backbone,
             feature_names,
             feature_strides) = self.get_backbone_from_registry(backbone)(pretrained=pretrained,
                                                                          in_chans=data_info.img_channel,
                                                                          out_indices=out_indices,
                                                                          out_channel=out_channel,
                                                                          last_maxpool=last_maxpool,
                                                                          )
        self.feature_names = feature_names
        self.feature_strides = feature_strides
        self.backbone: nn.Module = backbone
        self.head: RotateDetectionHead = self.build_head()

    @abstractmethod
    def build_head(self) -> RotateDetectionHead:
        pass

    def to_target_format(self, images, targets):
        return targets

    def to_metric_format(self, images, targets):
        metric_targets = deepcopy(targets)
        for idx, target in enumerate(targets):
            labels = [self.label2idx[lbl] for lbl in target["labels"]]
            labels = torch.tensor(labels, dtype=torch.float32, device=images.device)
            metric_targets[idx]["labels"] = labels
            metric_targets[idx]["boxes"] = metric_targets[idx]["rot_boxes"]
            angle = torch.deg2rad(metric_targets[idx]["boxes"][:, -1])
            if not self.clockwise:
                angle = -angle
            metric_targets[idx]["boxes"][:, -1] = angle
        return metric_targets

    def forward(self, images):
        x = self.backbone(images)
        x = self.head(x)
        return x

    def training_step(self, batch: Any, batch_idx: int) -> Any:
        images, targets = self._get_batch(batch)

        targets = self.to_target_format(images, targets)

        outputs = self.forward(images)
        loss_dict = self.head.loss(outputs, targets)

        total_loss = sum(loss_dict.values())
        log_dict = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in loss_dict.items()}
        log_dict["loss"] = total_loss.item()
        self.log_dict(log_dict,
                      on_step=True,
                      on_epoch=True,
                      prog_bar=True,
                      batch_size=len(images))
        return {"loss": total_loss}

    def validation_step(self, batch, batch_idx):
        images, targets = self._get_batch(batch)
        outs = self.forward(images)
        outs = self.head.decode_outputs(outs)

        input_sizes = [images.shape[-2:]] * images.shape[0]
        outs = self.head.postprocess_detections(outs, input_sizes)

        targets = self.to_metric_format(images, targets)

        logs = {}
        for name, metric in self.val_metrics.items():
            if isinstance(metric, torchmetrics.metric.Metric):
                if isinstance(metric, MeanAveragePrecision):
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

    def validation_epoch_end(self, outputs) -> None:
        for name, metric in self.val_metrics.items():
            if isinstance(metric, MeanAveragePrecision):
                logs = metric.compute()
                self.log_dict(logs, on_epoch=True, prog_bar=True)
                metric.reset()

    def predict(self, x, img_sizes, box_tfm=None,
                box_score_thresh=None,
                box_nms_thresh=None,
                box_detections_per_img=None,
                clockwise=None,
                **kwargs):
        x = x.to(self.device)
        outputs = self.forward(x)
        outputs = self.head.decode_outputs(outputs)
        p = self.hparams
        input_sizes = [x.shape[-2:]] * x.shape[0]
        return self.post_process(outputs, input_sizes, img_sizes, self.labelset,
                                 box_tfm,
                                 box_score_thresh=box_score_thresh if box_score_thresh is not None else p.box_score_thresh,
                                 box_nms_thresh=box_nms_thresh if box_nms_thresh is not None else p.box_nms_thresh,
                                 box_detections_per_img=box_detections_per_img if box_detections_per_img is not None
                                 else p.box_detections_per_img,
                                 clockwise=clockwise if clockwise is not None else p.clockwise,
                                 **kwargs)

    def _predict_dataloader(self, dataloader: DataLoader, **kwargs) -> List[Dict]:
        outputs = []
        for images, infos in tqdm(dataloader):
            images = images.to(self.device)
            outs = self.predict(images, [info.image_size for info in infos], **kwargs)
            outputs += outs
        return outputs

    def predict_dataset(self, dataset: ObjDetectionOrientedDataset,
                        bs=2,
                        num_workers=4,
                        box_tfm=None,
                        box_score_thresh=None,
                        box_nms_thresh=None,
                        box_detections_per_img=None,
                        **kwargs) -> ObjDetectionOrientedDataset:
        """
        Perform batch predict for a dataset, after finished, call `dataset.get_predict_infos()`
        to get predict results.
        Args:
            dataset (ObjDetectionOrientedDataset): dataset to be predict.
            bs (int): batch size for batch predict.
            num_workers (int): num workers for batch predict
            box_tfm (Callable): function to scale box.
            box_score_thresh (float): box score thres.
            box_nms_thresh (float): box nums thres
            box_detections_per_img (int): max num predict boxes for each image.
        Returns:
            dataset (ObjDetectionOrientedDataset)
        """

        dataset.clean_predict_infos()
        # Create a dataset which all data belong to validation.
        tmp_dataset = deepcopy(dataset)
        for info in tmp_dataset.infos:
            info.split_type = "val"

        dm = tmp_dataset.to_data_module(bs, num_workers=num_workers)

        predict_outputs = self._predict_dataloader(dm.val_dataloader(),
                                                   box_tfm=box_tfm,
                                                   box_score_thresh=box_score_thresh,
                                                   box_nms_thresh=box_nms_thresh,
                                                   box_detections_per_img=box_detections_per_img,
                                                   **kwargs)
        for i in range(len(dataset.infos)):
            info = dataset.infos[i]
            pred_info = predict_outputs[i]
            dataset.infos[i] = info + pred_info
        return dataset

    @classmethod
    def post_process(cls, outputs, input_sizes, image_sizes, classes,
                     box_tfm=None,
                     box_score_thresh=0.05,
                     box_nms_thresh=0.5,
                     box_detections_per_img=100,
                     clockwise=False,
                     **kwargs):
        """ Convert model outputs to human-readable results.
        Args:
            outputs (torch.Tensor):
                model forwards outputs with shape (B, N, 6 + n_classes), where B indicate the num of images,
                N indicate the number of candidate boxes, 6 indicate rbbox(5) and score(1)
            input_sizes (List[Tuple(int, int)]):
                model's input image sizes
            image_sizes (List[Tuple(int, int, int)]):
                real image's size
            classes (List[str]):
                labelset of model/dataset.
            box_tfm (Callable):
                a function to convert model's bbox output, example: `fn(box, input_size, image_size)`
                the box format should in form of [x, y, w, h, a]
        Returns (List[Dict]):
            A list where each dict in it contains following keys:
            - boxes (List[List[int]]): rbbox list, each one in form of [x, y, w, h, a]
            - labels (List[str]):  label list
            - scores (List[float]): score list
        """
        outputs = RotateDetectionHead.post_process(outputs, input_sizes,
                                                   box_score_thresh,
                                                   box_nms_thresh,
                                                   box_detections_per_img)

        keys = ['boxes', 'labels', 'scores']
        outputs = [[op[k].cpu().numpy() for k in keys] for op in outputs]
        results = cls._post_transform(outputs, input_sizes, image_sizes, classes, box_tfm, clockwise, **kwargs)
        return results

    @classmethod
    def _post_transform(cls, outputs, input_sizes, img_sizes, classes, box_tfm=None, clockwise=False, **kwargs):

        ypred = []
        for o, in_size, img_size in zip(outputs, input_sizes, img_sizes):
            boxes, labels, scores = o
            yp_bboxes = []
            yp_labels = []
            yp_scores = []
            for box, label, score in zip(boxes, labels, scores):
                if box_tfm:
                    box = box_tfm(box, in_size, img_size)
                else:
                    h_scale = img_size[0] / in_size[0]
                    w_scale = img_size[1] / in_size[1]
                    box = [box[0] * w_scale, box[1] * h_scale,
                           box[2] * w_scale, box[3] * h_scale,
                           box[4]]

                box = [i.item() for i in box]
                box[-1] = math.degrees(box[-1])
                if not clockwise:
                    box[-1] = -box[-1]

                yp_bboxes.append(box)
                yp_labels.append(classes[int(label)])
                yp_scores.append(score.item())
            yp = {'labels': yp_labels, 'rot_boxes': yp_bboxes, 'scores': yp_scores}
            ypred.append(yp)
        return ypred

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
