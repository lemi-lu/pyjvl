"""
Copyright (C) 2022 JABIL
"""
from functools import partial

import cv2
import numpy as np
from tqdm import auto
from copy import deepcopy
from typing import Optional, Union, Callable, Dict, List

import torch
from torch import nn
from torch import optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ...core.registry import Registry
from ..core.model import SegmentationHead
from .backbones import UNET_BACKBONES
from .decoder import UnetDecoder

from pyjvl.core.data import DatasetInfo
from pyjvl.core.data import SemanticSegmDataset
from pyjvl.core.utilities.region import mask_to_rle, rle_scale, rle_to_mask
from pyjvl.semantic_segm.core.model import SegmentationModel
from pyjvl.semantic_segm.core.losses import dice_loss, multiclass_dice_coeff, dice_coeff, tversky_loss


class DynamicUnet(SegmentationModel):
    backbones: Registry = UNET_BACKBONES

    def __init__(self,
                 data_info: DatasetInfo,
                 encoder_name: str = "resnet18",
                 encoder_depth: int = 5,
                 pretrained: Union[bool, str] = True,
                 decoder_use_batchnorm: bool = True,
                 decoder_channels: List[int] = (256, 128, 64, 32, 16),
                 decoder_attention_type: Optional[str] = None,
                 in_channels: int = 3,
                 multi_labels: bool = False,
                 learning_rate: float = 1e-4,
                 optimizer: str = "AdamW",
                 lr_scheduler: Union[str, Callable] = None,
                 loss_func: str = 'dice',
                 metrics=None,
                 ):
        """Unet_ is a fully convolution neural network for image semantic segmentation. Consist of *encoder*
        and *decoder* parts connected with *skip connections*. Encoder extract features of different spatial
        resolution (skip connections) which are used by decoder to define accurate segmentation mask.
        Use *concatenation* for fusing decoder blocks with skip connections.

        Args:
            data_info: the information of input images,
                    e.g:(labelset=['background', 'label1', 'label2'], img_channel=3, multi_label=True)
            encoder_name: Name of the classification model that will be used as an encoder (backbone)
                    to extract features of different spatial resolution
            encoder_depth: A number of stages used in encoder in range [3, 5]. Each stage generate features
                    two times smaller in spatial dimensions than previous one (e.g. for depth 0 we will have features
                    with shapes [(N, C, H, W),], for depth 1 - [(N, C, H, W), (N, C, H // 2, W // 2)] and so on).
                    Default is 5
            pretrained: One of **False** (not pretrained weights), **"True"** (pre-training on ImageNet)
            decoder_use_batchnorm: If **True**, BatchNorm2d layer between Conv2D and Activation layers
                    is used. If **"inplace"** InplaceABN will be used, allows to decrease memory consumption.
                    Available options are **True, False, "inplace"**
            decoder_channels: List of integers which specify **in_channels** parameter for convolutions used in decoder.
                    Length of the list should be the same as **encoder_depth**
            decoder_attention_type: Attention module used in decoder of the model. Available options are
                    **None** and **scse** (https://arxiv.org/abs/1808.08127).
            multi_labels: Whether a pixel can belong to multiple labels. Default: False.
            in_channels: A number of input channels for the model, default is 3 (RGB images)
            loss_func: when optimizing the model, the loss function can be selected : [dice, tversky]

        Returns:
            ``torch.nn.Module``: DynamicUnet
        """

        self.hparams.update({
            'data_info': data_info,
            'encoder_name': encoder_name,
            'encoder_depth': encoder_depth,
            'pretrained': pretrained,
            'decoder_use_batchnorm': decoder_use_batchnorm,
            'decoder_channels': decoder_channels,
            'decoder_attention_type': decoder_attention_type,
            'in_channels': in_channels,
            'multi_labels': multi_labels,
            'learning_rate': learning_rate,
            'optimizer': optimizer,
            'lr_scheduler': lr_scheduler,
            'metrics': metrics,
        })

        super().__init__(learning_rate, optimizer, lr_scheduler, metrics)

        self.labelset = data_info.labelset
        self.multi_label = data_info.multi_label
        self.num_classes = len(self.labelset)
        self.data_info = data_info
        self.multi_labels = multi_labels

        self.encoder = self.get_backbone_from_registry(encoder_name)(in_channels=in_channels,
                                                                     depth=encoder_depth,
                                                                     pretrained=pretrained)

        self.decoder = UnetDecoder(
            encoder_channels=self.encoder.out_channels,
            decoder_channels=decoder_channels,
            n_blocks=encoder_depth,
            use_batchnorm=decoder_use_batchnorm,
            center=True if encoder_name.startswith("vgg") else False,
            attention_type=decoder_attention_type,
        )

        self.segmentation_head = SegmentationHead(
            in_channels=decoder_channels[-1],
            out_channels=self.num_classes,
            kernel_size=3,
        )

        self.initialize()
        if multi_labels:
            self.criterion = nn.BCEWithLogitsLoss()
            self.logit_func = torch.sigmoid
        else:
            self.criterion = nn.CrossEntropyLoss()
            self.logit_func = partial(F.softmax, dim=-1)
        self.loss_func = loss_func

    def to_target_format(self, images, targets):
        device = images.device
        bs, in_channel, img_h, img_w = images.shape

        masks = torch.zeros((bs, self.num_classes, img_h, img_w),
                            dtype=torch.float32, device=device)

        for i, target in enumerate(targets):
            tmp_mask = target.to_mask(self.labelset, (img_h, img_w))
            tmp_mask = torch.from_numpy(tmp_mask.astype(np.float32)).permute(2, 0, 1)
            masks[i] = tmp_mask
        return masks

    def training_step(self, batch, batch_nb):
        if len(batch) == 1:
            images, targets = [], []
            for batch_i in batch:
                bx, by = batch_i
                images.append(bx)
                targets += by
            images = torch.cat(images, dim=0)
        else:
            images, targets = batch

        h, w = images.shape[2:]
        # Check that image dimensions are divisible by 32,
        assert h % 32 == 0 and w % 32 == 0

        true_masks = self.to_target_format(images, targets)
        masks_pred = self.forward(images)
        if self.loss_func == 'dice':
            loss = self.criterion(masks_pred, true_masks) \
                   + dice_loss(self.logit_func(masks_pred).float(),
                               true_masks,
                               multiclass=True)
        else:
            loss = self.criterion(masks_pred, true_masks) \
                   + tversky_loss(self.logit_func(masks_pred).float(), true_masks)

        log_dict = {"train_loss": loss.item()}
        self.log_dict(log_dict,
                      on_epoch=True,
                      prog_bar=True,
                      batch_size=len(batch))

        return {
            "loss": loss,
        }

    def validation_step(self, batch, batch_idx):
        images, targets = batch

        # Check that image dimensions are divisible by 32,
        h, w = images.shape[2:]

        assert h % 32 == 0 and w % 32 == 0
        dice_score = 0

        mask_true = self.to_target_format(images, targets)
        mask_pred = self.forward(images)
        if self.loss_func == 'dice':
            val_loss = self.criterion(mask_pred, mask_true) \
                       + dice_loss(self.logit_func(mask_pred).float(),
                                   mask_true,
                                   multiclass=True)
        else:
            val_loss = self.criterion(mask_pred, mask_true) \
                       + tversky_loss(self.logit_func(mask_pred).float(), mask_true)

        if len(self.labelset) == 1:
            mask_pred = (F.sigmoid(mask_pred) > 0.5).float()
            # compute the Dice score
            dice_score += dice_coeff(mask_pred, mask_true, reduce_batch_first=False)
        else:
            mask_pred = F.one_hot(mask_pred.argmax(dim=1), len(self.labelset)).permute(0, 3, 1, 2).float()
            # compute the Dice score, ignoring background
            dice_score += multiclass_dice_coeff(mask_pred[:, 1:, ...], mask_true[:, 1:, ...],
                                                reduce_batch_first=False)

        log_dict = {"dice_score": dice_score,
                    "val_loss": val_loss}

        self.log_dict(log_dict,
                      on_epoch=True,
                      prog_bar=True,
                      batch_size=len(batch))

        return {
            "dice_score": dice_score,
        }

    def predict(self, x, img_sizes, area_threshold=30, width_threshold=0, height_threshold=0, rle_tfm=None,
                seg_threshold=0, **kwargs):
        """Inference method. Switch model to `eval` mode, call `.forward(x)` with `torch.no_grad()`
        Args:
            x: 4D torch tensor with shape (batch_size, channels, height, width)
            img_sizes: The width and height of the original image
            seg_threshold: Float, 0~1, to segment the foreground. If > seg_threshold, the pixel will be foreground.
            area_threshold: Float (in network's input_shape), filter mask region by setting area threshold.
            width_threshold: Float (in network's input_shape), filter mask region by setting width threshold.
            height_threshold: Float (in network's input_shape), filter mask region by setting height threshold.
            rle_tfm: If there is a data transform, it needs to be done
        Return:
            outputs: [{
                    "regions": all_regions[i], # regions output format is : [[xs1, xe1, y1], [xs2, xe2, y2], ....]
                    "labels": all_labels[i],  # labels output format is : ['defect', 'defect', ...]
                    "scores": all_scores[i],  # scores output format is : [0.8, 0.7, ...]
                },...]
        """
        x = x.to(self.device)
        outputs = self.forward(x)
        input_sizes = [x.shape[-2:]] * x.shape[0]
        return DynamicUnet.post_process(outputs,
                                        input_sizes=input_sizes,
                                        img_sizes=img_sizes,
                                        classes=self.labelset,
                                        area_threshold=area_threshold,
                                        width_threshold=width_threshold,
                                        height_threshold=height_threshold,
                                        rle_tfm=rle_tfm,
                                        seg_threshold=seg_threshold,
                                        multi_labels=self.multi_labels,
                                        **kwargs)

    @classmethod
    def _to_regions_with_single_label(cls, prob_outputs, input_sizes, img_sizes, classes,
                                      area_threshold, width_threshold, height_threshold,
                                      seg_threshold,
                                      rle_tfm=None):
        all_regions = []
        all_scores = []
        all_labels = []
        for pred_i, input_size, img_size in zip(prob_outputs, input_sizes, img_sizes):
            # get label connected regions of an integer array.
            # Get how many categories the picture predicts
            pred_score, pred_class_id = pred_i.max(dim=0)
            # get measure properties of labeled image regions.
            pred_class_id = pred_class_id.cpu().numpy().astype(np.uint8)
            # stats: (num,5), 5: (x_l, y_t, w, h, area); centroids: (num, 2), 2: (x_c, y_c); label: (H,W), ndarray, elem is 0~num_comp-1
            num_comp, label, stats, centroids = cv2.connectedComponentsWithStats(pred_class_id, connectivity=8)
            single_scores = []
            single_regions = []
            single_labels = []
            idxs_ignore = []
            for idx, stat in enumerate(stats):
                l_x, l_y, l_w, l_h, l_area = stat
                if l_area < area_threshold or l_w < width_threshold or l_h < height_threshold:
                    idxs_ignore.append(idx)
            pred_score_arr = pred_score.cpu().numpy()
            for k in range(1, num_comp):
                if len(idxs_ignore) > 0 and k in idxs_ignore:
                    continue
                current_label_mask = label.copy()
                current_label_mask[current_label_mask != k] = 0
                rle = mask_to_rle(current_label_mask)
                if len(rle) > 0:
                    # connot use centroid, because centroids may be not in concave region
                    x_pixel, y_pixel = rle[0][0], rle[0][-1]
                    score_m = pred_score_arr[current_label_mask == k].max()
                    single_scores.append(float(score_m))
                    current_class_id = pred_class_id[y_pixel, x_pixel]
                    single_labels.append(classes[current_class_id])
                    if rle_tfm is not None:
                        rle = rle_tfm(rle, input_size, img_size)
                    else:
                        _h_scale_ratio = img_size[0] / input_size[0]
                        _w_scale_ratio = img_size[1] / input_size[1]
                        rle = rle_scale(rle, _w_scale_ratio, _h_scale_ratio)
                    single_regions.append(rle)
            all_regions.append(single_regions)
            all_scores.append(single_scores)
            all_labels.append(single_labels)
        return all_regions, all_scores, all_labels

    @classmethod
    def _to_regions_with_multi_label(cls, prob_outputs, input_sizes, img_sizes, classes,
                                     area_threshold, width_threshold, height_threshold,
                                     seg_threshold,
                                     rle_tfm=None):
        """
        Args:
            prob_outputs (torch.Tensor)
        """
        all_regions = []
        all_scores = []
        all_labels = []

        pred_masks = (prob_outputs > seg_threshold).cpu().numpy()
        prob_outputs = prob_outputs.cpu().numpy()
        for prob, pred_mask, input_size, img_size in zip(prob_outputs, pred_masks, input_sizes, img_sizes):

            single_scores = []
            single_regions = []
            single_labels = []

            for cls_idx in range(1, len(classes)):
                pred_i = pred_mask[cls_idx].astype(np.uint8)  # (ih, iw)
                prob_i = prob[cls_idx]
                num_comp, label, stats, centroids = cv2.connectedComponentsWithStats(pred_i, connectivity=8)

                remain_regions = []
                remain_idxs = []

                # only background
                if len(stats) < 1:
                    continue

                # filter out all that do not meet the criteria. (except background)
                for idx in range(1, len(stats)):
                    stat = stats[idx]
                    l_x, l_y, l_w, l_h, l_area = stat
                    if not (l_area < area_threshold or l_w < width_threshold or l_h < height_threshold):
                        remain_regions.append([l_x, l_y, l_w, l_h])
                        remain_idxs.append(idx)

                for remain_region, remain_idx in zip(remain_regions, remain_idxs):
                    l_x, l_y, l_w, l_h = remain_region
                    # clip region from label_mask and prob_mask
                    region_lbl = label[l_y:l_y + l_h, l_x:l_x + l_w]
                    region_prob = prob_i[l_y:l_y + l_h, l_x:l_x + l_w]
                    cur_mask = region_lbl == remain_idx
                    cur_prob = float(region_prob[cur_mask].max())
                    rle = mask_to_rle(cur_mask)

                    # add offsets to rle
                    rle[:, 0] += l_x
                    rle[:, 1] += l_x
                    rle[:, 2] += l_y

                    if len(rle) > 0:
                        single_scores.append(cur_prob)
                        single_labels.append(classes[cls_idx])
                        if rle_tfm is not None:
                            rle = rle_tfm(rle, input_size, img_size)
                        else:
                            _h_scale_ratio = img_size[0] / input_size[0]
                            _w_scale_ratio = img_size[1] / input_size[1]
                            rle = rle_scale(rle, _w_scale_ratio, _h_scale_ratio)
                        single_regions.append(rle)
            all_regions.append(single_regions)
            all_scores.append(single_scores)
            all_labels.append(single_labels)
        return all_regions, all_scores, all_labels

    @classmethod
    def post_process(cls, output, input_sizes, img_sizes, classes, area_threshold, width_threshold, height_threshold,
                     rle_tfm=None, seg_threshold=0, with_logits=True, multi_labels=False, **kwargs):
        """
        Args:
            output: output from model
            input_sizes: List[Tuple(int, int)], model's input image sizes
            img_sizes: List[Tuple(int, int, int)] ,real image's size
            classes: List[str], labelset of model/dataset.
            seg_threshold: Float, 0~1, to segment the foreground. If > seg_threshold, the pixel will be foreground.
            area_threshold: Float (in network's input_shape), filter mask region by setting area threshold.
            width_threshold: Float (in network's input_shape), filter mask region by setting width threshold.
            height_threshold: Float (in network's input_shape), filter mask region by setting height threshold.
            rle_tfm: Callable, a function to convert model's masks output, example: `fn(mask, input_size, image_size)
            with_logits (bool): indicate the output is logits.
            multi_labels (bool): indicate how to solve the logits, 'sigmoid' when Ture, 'softmax' when False
        Return:
            outputs: [{
                    "regions": all_regions[i], # regions output format is : [[xs1, xe1, y1], [xs2, xe2, y2], ....]
                    "labels": all_labels[i],  # labels output format is : ['defect', 'defect', ...]
                    "scores": all_scores[i],  # scores output format is : [0.8, 0.7, ...]
                },...]
        """
        if isinstance(output, np.ndarray):
            output = torch.from_numpy(output)
        if with_logits:
            if multi_labels:
                prob_outputs = F.sigmoid(output).float()  # (N, num_class, H, W)
            else:
                prob_outputs = F.softmax(output, dim=1).float()
        else:
            prob_outputs = output.float()
        # The result of each image prediction is converted to mask image
        if seg_threshold > 0:
            prob_outputs[prob_outputs < seg_threshold] = 0

        if multi_labels:
            all_regions, all_scores, all_labels = cls._to_regions_with_multi_label(prob_outputs, input_sizes,
                                                                                   img_sizes, classes,
                                                                                   area_threshold, width_threshold,
                                                                                   height_threshold,
                                                                                   seg_threshold,
                                                                                   rle_tfm)
        else:
            all_regions, all_scores, all_labels = cls._to_regions_with_single_label(prob_outputs, input_sizes,
                                                                                    img_sizes,
                                                                                    classes,
                                                                                    area_threshold, width_threshold,
                                                                                    height_threshold,
                                                                                    seg_threshold,
                                                                                    rle_tfm)

        outputs = torch.jit.annotate(List[Dict[str, torch.Tensor]], [])
        num_images = len(all_regions)
        for i in range(num_images):
            outputs.append(
                {
                    "regions": all_regions[i],
                    "labels": all_labels[i],
                    "scores": all_scores[i],
                }
            )
        return outputs

    def _predict_dataloader(self, dataloader: DataLoader, **kwargs) -> List[Dict]:
        outputs = []
        for images, infos in auto.tqdm(dataloader):
            images = images.to(self.device)
            outs = self.predict(images, [info.image_size for info in infos], **kwargs)
            outputs += outs
        return outputs

    def predict_dataset(self, dataset: SemanticSegmDataset,
                        bs=2,
                        num_workers=4,
                        **kwargs) -> SemanticSegmDataset:
        dataset.clean_predict_infos()
        # Create a dataset which all data belong to test.
        tmp_dataset = deepcopy(dataset)
        for info in tmp_dataset.infos:
            info.split_type = "val"

        dm = tmp_dataset.to_data_module(bs, num_workers=num_workers)
        predict_outputs = self._predict_dataloader(dm.val_dataloader(),
                                                   **kwargs)

        for i in range(len(dataset.infos)):
            info = dataset.infos[i]
            pred_info = predict_outputs[i]
            dataset.infos[i] = info + pred_info
        return dataset
