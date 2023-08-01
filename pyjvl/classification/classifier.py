'''
Copyright (C) 2022 JABIL

'''
from copy import deepcopy
from enum import Enum
from functools import partial
from types import FunctionType
from typing import Optional, Callable, Any, Tuple, Union, Mapping, Sequence, List, Dict

import numpy
import numpy as np
import torch
import torch.nn.functional as F
import torchmetrics
from torch import Tensor
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics import Metric, F1Score, Accuracy

from pyjvl import ClassificationDataset
from pyjvl.classification.backbones import CLASSIFIER_BACKBONES
from pyjvl.classification.heads import CLASSIFIER_HEADS
from pyjvl.core.data import DatasetInfo
from pyjvl.core.model import GeneralModel
from pyjvl.core.registry import Registry
from pyjvl.core.utilities.apply_func import get_callable_dict
from pyjvl.core.utilities import tqdm


class OutputKeys(Enum):
    OUTPUT = "y_hat"
    TARGET = "y"
    LOGS = "logs"
    LOSS = "loss"
    BATCH_SIZE = "batch_size"

    def __hash__(self):
        return hash(self.value)


class Classifier(GeneralModel):
    backbones: Registry = CLASSIFIER_BACKBONES
    heads: Registry = CLASSIFIER_HEADS

    def __init__(self,
                 data_info: DatasetInfo = None,
                 backbone: Union[str, Tuple[nn.Module, int]] = "swsl_resnet18",
                 head: Union[str, FunctionType, nn.Module] = "linear",
                 pool_type: Optional[str] = "avg",
                 class_weights: Optional[Dict] = None,
                 pretrained: Union[bool, str] = True,
                 learning_rate: float = None,
                 optimizer: str = "Adam",
                 lr_scheduler: Union[str, Callable] = None,
                 metrics=None):
        self.hparams.update({
            'data_info': data_info,
            'backbone': backbone,
            'head': head,
            'pool_type': pool_type,
            'pretrained': pretrained,
            'learning_rate': learning_rate,
            'optimizer': optimizer,
            'lr_scheduler': lr_scheduler,
            'metrics': metrics
            })

        metrics = self._build(len(data_info.labelset), metrics, data_info.multi_label)

        super().__init__(learning_rate, optimizer, lr_scheduler, metrics)

        assert data_info is not None, "The `data_info` can not be None"

        self.labelset = data_info.labelset
        self.multi_label = data_info.multi_label
        self.num_classes = len(self.labelset)

        if class_weights is not None:
            weights = [class_weights[k] if k in class_weights else 1.0 for k in self.labelset]
            self.register_buffer("class_weights", torch.tensor(weights))
        else:
            self.class_weights = None

        loss_fn = (partial(F.binary_cross_entropy_with_logits, pos_weight=self.class_weights)
                   if data_info.multi_label else
                   partial(F.cross_entropy, weight=self.class_weights))
        self.loss_fn = get_callable_dict(loss_fn)

        if isinstance(backbone, tuple):
            backbone, num_features = backbone
        else:
            backbone, num_features = self.get_backbone_from_registry(backbone)(pretrained=pretrained,
                                                                               in_chans=data_info.img_channel)

        if isinstance(head, str):
            head = self.get_head_from_registry(head)(num_features=num_features,
                                                     num_classes=self.num_classes,
                                                     pool_type=pool_type)
        else:
            head = head(num_features, self.num_classes, pool_type) if isinstance(head, FunctionType) else head

        self.backbone = backbone
        self.head = head

        self.label2idx = {lbl: idx for idx, lbl in enumerate(self.labelset)}

    def _build(
            self,
            num_classes: int,
            metrics: Union[Metric, Mapping, Sequence, None] = None,
            multi_label: bool = False,
    ):

        if metrics is None:
            metrics = F1Score(num_classes) if (multi_label and num_classes) else Accuracy()
        return metrics

    def to_target_format(self, x: Tensor, y: Any) -> Any:
        if not self.multi_label:
            assert sum(len(lbl["labels"]) for lbl in y) == len(y), \
                f"The model with `multi_label`={self.multi_label}, but dataset return multi label."
            y = [self.label2idx[lbl["labels"][0]] for lbl in y]
            y = torch.tensor(y).long().to(x.device)
        else:
            gt = torch.zeros((len(y), self.num_classes), dtype=torch.long)
            for i, lbl in enumerate(y):
                yi = gt[i]
                for lbli in lbl["labels"]:
                    yi[self.label2idx[lbli]] = 1
            y = gt.type_as(x)
        return y

    def to_metrics_format(self, y_hat: Any, y: Any) -> Any:
        if self.multi_label:
            return torch.sigmoid(y_hat), y.long()
        return torch.softmax(y_hat, dim=1), y.long()

    def step(self, batch: Any, batch_idx: int, metrics: nn.ModuleDict) -> Any:
        """
        Core logic for the training/validation step.
        Includes:
            - Inference on the current batch
            - Calculating the loss
            - Calculating relevant metrics

        Override for custom behavior.

        Args:
            batch: The output of your dataloader. Can either be a single Tensor or a list of Tensors.
            batch_idx: Integer displaying index of this batch.
            metrics: A module dict containing metrics for calculating relevant training statitics
        Returns:
            A dict containing both the loss and relevant metrics. In validation loss may be empty.
        """

        x, y = batch
        y_hat = self(x)
        y = self.to_target_format(x, y)

        losses = {name: l_fn(y_hat, y) for name, l_fn in self.loss_fn.items()}

        # Convert to `metric` fn supported format.
        y_hat_metric, y_metric = self.to_metrics_format(y_hat, y)

        logs = {}
        for name, metric in metrics.items():
            if isinstance(metric, torchmetrics.metric.Metric):
                metric(y_hat_metric, y_metric)
                logs[name] = metric  # log the metric itself if it is of type Metric
            else:
                logs[name] = metric(y_hat_metric, y_metric)

        logs.update(losses)
        output = {OutputKeys.LOSS: sum(losses.values()),
                  OutputKeys.LOGS: logs}
        return output

    def training_step(self, batch: Any, batch_idx: int) -> Any:
        output = self.step(batch, batch_idx, self.train_metrics)
        self.log_dict(
            {f"train_{k}": v for k, v in output[OutputKeys.LOGS].items()},
            on_step=True,
            on_epoch=True,
            prog_bar=True
        )
        return output[OutputKeys.LOSS]

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        output = self.step(batch, batch_idx, self.val_metrics)
        self.log_dict(
            {f"val_{k}": v for k, v in output[OutputKeys.LOGS].items()},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    def test_step(self, batch: Any, batch_idx: int) -> None:
        output = self.step(batch, batch_idx, self.test_metrics)
        self.log_dict(
            {f"test_{k}": v for k, v in output[OutputKeys.LOGS].items()},
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

    @classmethod
    def post_process(cls, outputs, labelset, multi_label: bool, topk=1):
        if isinstance(outputs, np.ndarray):
            outputs = torch.from_numpy(outputs)

        if multi_label:
            y_hat = torch.sigmoid(outputs)
        else:
            y_hat = torch.softmax(outputs, dim=-1)
        topk_scores, topk_indices = torch.topk(y_hat, topk, dim=-1)
        outputs = []
        for bi in range(len(y_hat)):
            pred = {"labels": [labelset[int(idx)] for idx in topk_indices[bi]],
                    "scores": [float(sc) for sc in topk_scores[bi]]}
            outputs.append(pred)
        return outputs

    def forward(self, x: Any) -> Any:
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = self.backbone(x)
        return self.head(x)

    def predict(self, x: Tensor, topk=1, *args, **kwargs):
        x = x.to(self.device)
        outputs = self(x)
        return self.__class__.post_process(outputs, self.labelset, self.multi_label, topk)

    def _predict_dataloader(self, dataloader: DataLoader, topk, **kwargs) -> List[Dict]:
        outputs = []
        for images, infos in tqdm(dataloader, desc="predict"):
            images = images.to(self.device)
            outs = self.predict(images, topk, **kwargs)
            outputs = outputs + outs
        return outputs

    def predict_dataset(self, dataset: ClassificationDataset,
                        bs=2,
                        num_workers=4,
                        topk=-1,
                        **kwargs):
        dataset.clean_predict_infos()
        tmp_dataset = deepcopy(dataset)
        for info in tmp_dataset.infos:
            info.split_type = "val"

        dm = tmp_dataset.to_data_module(bs, num_workers=num_workers)

        if topk == -1:
            topk = len(self.labelset)
        predict_outputs = self._predict_dataloader(dm.val_dataloader(), topk, **kwargs)

        for i in range(len(dataset.infos)):
            info = dataset.infos[i]
            pred_info = predict_outputs[i]
            dataset.infos[i] = info + pred_info
        return dataset
