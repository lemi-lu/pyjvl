'''
Copyright (C) 2022 JABIL

'''
from typing import Union, Callable, Tuple, List

from torch import nn
from torchmetrics.detection import MeanAveragePrecision

from pyjvl.core.data import DatasetInfo
from pyjvl.core.model import GeneralModel


class Detection(GeneralModel):

    def __init__(self,
                 data_info: DatasetInfo,
                 backbone: Union[str, Tuple[nn.Module, List[str], List]] = "swsl_resnet18",
                 out_indices: Tuple[int] = (1, 2, 3),
                 out_channel: int = 256,
                 last_maxpool: bool = True,
                 pretrained: Union[bool, str] = True,
                 loss_fn=None,
                 learning_rate: float = None,
                 optimizer: str = "Adam",
                 lr_scheduler: Union[str, Callable] = None,
                 metrics=None,
                 ):
        if metrics is None:
            metrics = MeanAveragePrecision()

        super().__init__(loss_fn, learning_rate, optimizer, lr_scheduler, metrics)
        self.labelset = data_info.labelset
        self.multi_label = data_info.multi_label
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
        self.backbone = backbone

    @classmethod
    def post_process(cls, outputs, input_sizes, img_sizes, classes, box_tfm=None, **kwargs):
        """
        @param outputs:
            outputs from model, a tuple of (boxes, labels, scores)
        @param input_sizes: List[Tuple(int, int)]
            model's input image sizes
        @param img_sizes: List[Tuple(int, int, int)]
            real image's size
        @param classes: List[str]
            labelset of model/dataset.
        @param box_tfm: Callable
            a function to convert model's bbox output, example: `fn(box, input_size, image_size)`
            the bbox output should in form of [l, t, r, b]
        """
        ypred = []
        for o, in_size, img_size in zip(outputs, input_sizes, img_sizes):
            boxes, labels, scores = o
            yp_bboxes = []
            yp_labels = []
            yp_scores = []
            for box, label, score in zip(boxes, labels, scores):
                if box_tfm:
                    box = box_tfm(box, in_size, img_size)
                l, t, r, b = box
                yp_bboxes.append([l, t, r, b])
                yp_labels.append(classes[int(label)])
                yp_scores.append(score)
            yp = {'labels': yp_labels, 'boxes': yp_bboxes, 'scores': yp_scores}
            ypred.append(yp)
        return ypred
