'''
Copyright (C) 2022 JABIL

'''
from abc import abstractmethod
from copy import deepcopy
from typing import Union, Callable, Tuple, List, Dict

from torch import nn
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision

from pyjvl.core.data import DatasetInfo
from pyjvl.core.data import ObjDetectionDataset
from pyjvl.core.model import GeneralModel
from pyjvl.core.utilities import tqdm


class Detection(GeneralModel):

    def __init__(self,
                 data_info: DatasetInfo,
                 backbone: Union[str, Tuple[nn.Module, List[str], List]] = "swsl_resnet18",
                 out_indices: Tuple[int] = (1, 2, 3),
                 out_channel: int = 256,
                 last_maxpool: bool = True,
                 pretrained: Union[bool, str] = True,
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

    @abstractmethod
    def predict(self, x, img_sizes, box_tfm=None,
                box_score_thresh=None,
                box_nms_thresh=None,
                box_detections_per_img=None,
                **kwargs
                ) -> List[Dict]:
        pass

    def _predict_dataloader(self, dataloader: DataLoader, **kwargs) -> List[Dict]:
        outputs = []
        for images, infos in tqdm(dataloader, desc="predict"):
            images = images.to(self.device)
            outs = self.predict(images, [info.image_size for info in infos], **kwargs)
            outputs += outs
        return outputs

    def predict_dataset(self, dataset: ObjDetectionDataset,
                        bs=2,
                        num_workers=4,
                        box_tfm=None,
                        box_score_thresh=None,
                        box_nms_thresh=None,
                        box_detections_per_img=None,
                        **kwargs) -> ObjDetectionDataset:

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
                else:
                    h_scale = img_size[0] / in_size[0]
                    w_scale = img_size[1] / in_size[1]
                    box = [box[0] * w_scale, box[1] * h_scale,
                           box[2] * w_scale, box[3] * h_scale]
                box = [i.item() for i in box]
                l, t, r, b = box
                yp_bboxes.append([l, t, r, b])
                yp_labels.append(classes[int(label)])
                yp_scores.append(score.item())
            yp = {'labels': yp_labels, 'boxes': yp_bboxes, 'scores': yp_scores}
            ypred.append(yp)
        return ypred
