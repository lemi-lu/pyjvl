"""
Copyright (C) 2022 JABIL
"""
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
from pyjvl.core.utilities.region import mask_to_rle
from pyjvl.semantic_segm.core.model import SegmentationModel
from pyjvl.semantic_segm.core.losses import dice_loss, multiclass_dice_coeff, dice_coeff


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
                 learning_rate: float = '1e-4',
                 optimizer: str = "AdamW",
                 lr_scheduler: Union[str, Callable] = None,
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
            in_channels: A number of input channels for the model, default is 3 (RGB images)

        Returns:
            ``torch.nn.Module``: DynamicUnet
        """

        self.save_hyperparameters()

        super().__init__(learning_rate, optimizer, lr_scheduler, metrics)

        self.labelset = data_info.labelset
        self.multi_label = data_info.multi_label
        self.num_classes = len(self.labelset)
        self.data_info = data_info

        self.hparams.update({'classes': self.num_classes,
                             'img_channels': in_channels,
                             'learning_rate': learning_rate,
                             })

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
        self.criterion = nn.CrossEntropyLoss()
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        optimizer = optim.AdamW(model_parameters, lr=learning_rate, weight_decay=1e-3)
        # goal: maximize Dice score
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=2)

    def to_target_format(self, images, targets):
        device = images.device
        bs, in_channel, img_h, img_w = images.shape

        masks = torch.zeros((bs, self.num_classes, img_h, img_w),
                            dtype=torch.float32, device=device)

        for i, target in enumerate(targets):
            tmp_mask = target.to_mask(self.labelset, (img_h, img_w))
            for label in target['labels']:
                idx = self.labelset.index(label)
                masks[i, idx] = torch.from_numpy(tmp_mask.astype(np.float32))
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
        loss = self.criterion(masks_pred, true_masks) \
            + dice_loss(F.softmax(masks_pred, dim=1).float(),
                        true_masks,
                        multiclass=True)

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
        val_loss = self.criterion(mask_pred, mask_true) \
                   + dice_loss(F.softmax(mask_pred, dim=1).float(),
                               mask_true,
                               multiclass=True)

        if len(self.labelset) == 1:
            mask_pred = (F.sigmoid(mask_pred) > 0.5).float()
            # compute the Dice score
            dice_score += dice_coeff(mask_pred, mask_true, reduce_batch_first=False)
        else:
            mask_pred = F.one_hot(mask_pred.argmax(dim=1), len(self.labelset)).permute(0, 3, 1, 2).float()
            # compute the Dice score, ignoring background
            dice_score += multiclass_dice_coeff(mask_pred[:, 1:, ...], mask_true[:, 1:, ...],
                                                reduce_batch_first=False)

        self.scheduler.step(dice_score)

        log_dict = {"dice_score": dice_score,
                    "val_loss": val_loss}

        self.log_dict(log_dict,
                      on_epoch=True,
                      prog_bar=True,
                      batch_size=len(batch))

        return {
            "dice_score": dice_score,
        }

    def predict(self, x, img_sizes, area_threshold=100, width_threshold=10, height_threshold=10, mask_tfm=None):
        """Inference method. Switch model to `eval` mode, call `.forward(x)` with `torch.no_grad()`
        Args:
            x: 4D torch tensor with shape (batch_size, channels, height, width)
            img_sizes: The width and height of the original image
            area_threshold: Float, filter mask region by setting area threshold.
            width_threshold: Float, filter mask region by setting width threshold.
            height_threshold: Float, filter mask region by setting height threshold.
            mask_tfm: If there is a data transform, it needs to be done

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
        return DynamicUnet.post_processing(outputs,
                                           input_sizes=input_sizes,
                                           img_sizes=img_sizes,
                                           classes=self.labelset,
                                           area_threshold=area_threshold,
                                           width_threshold=width_threshold,
                                           height_threshold=height_threshold,
                                           mask_tfm=mask_tfm)

    @classmethod
    def post_processing(cls, output, input_sizes, img_sizes, classes, area_threshold, width_threshold, height_threshold,
                        mask_tfm=None):
        """
        Args:
            output: output from model
            input_sizes: List[Tuple(int, int)], model's input image sizes
            img_sizes: List[Tuple(int, int, int)] ,real image's size
            classes: List[str], labelset of model/dataset.
            area_threshold: Float, filter mask region by setting area threshold.
            width_threshold: Float, filter mask region by setting width threshold.
            height_threshold: Float, filter mask region by setting height threshold.
            mask_tfm: Callable, a function to convert model's masks output, example: `fn(mask, input_size, image_size)

        Return:
            outputs: [{
                    "regions": all_regions[i], # regions output format is : [[xs1, xe1, y1], [xs2, xe2, y2], ....]
                    "labels": all_labels[i],  # labels output format is : ['defect', 'defect', ...]
                    "scores": all_scores[i],  # scores output format is : [0.8, 0.7, ...]
                },...]
        """
        all_regions = []
        all_scores = []
        all_labels = []
        prob_outputs = F.softmax(output, dim=1).float()
        # The result of each image prediction is converted to mask image
        for pred_i, input_size, img_size in zip(prob_outputs, input_sizes, img_sizes):
            pred_thresh, pred_mask = pred_i.max(dim=0)
            # get label connected regions of an integer array.
            # Get how many categories the picture predicts
            pred_label_num = list(set(pred_mask.flatten().tolist()))
            scores = []
            info_regions = []
            info_labels = []
            for i in range(1, len(pred_label_num)):
                pixel_label = pred_label_num[i]
                pred_i_mask = deepcopy(pred_mask)
                pred_i_mask[pred_i_mask != pixel_label] = 0
                pred_i_label = classes[pixel_label]
                pred_i_mask = pred_i_mask.cpu().numpy().astype(np.uint8)
                # get measure properties of labeled image regions.
                num_labels, label, stats, centroids = cv2.connectedComponentsWithStats(pred_i_mask, connectivity=8)
                update_centroids = []
                for idx, stats_centroids in enumerate(zip(stats, centroids)):
                    (l_x, l_y, l_w, l_h, l_area), centroid = stats_centroids
                    if l_area < area_threshold or l_w < width_threshold or l_h < height_threshold:
                        # Filter out the region area less than the region area
                        label[label == idx] = 0
                        num_labels = num_labels - 1
                    else:
                        update_centroids.append(centroid)
                # add score by the central point of each connected region
                for idx in range(1, len(update_centroids)):
                    center_x, center_y = update_centroids[idx]
                    scores.append(float(pred_thresh[int(center_x)][int(center_y)]))
                # Constructing a fake labelset and converting mask format
                pred_labels = [pred_i_label for _ in range(num_labels)]
                pred_i_label = np.array(np.squeeze(label), dtype=np.uint16)
                if mask_tfm:
                    pred_i_label = mask_tfm(pred_i_label, input_size, img_size)
                mask_num = list(set(pred_i_label.flatten().tolist()))
                for idx in range(1, len(mask_num)):
                    single_mask_num = mask_num[idx]
                    single_pred_label = pred_i_label.copy()
                    single_pred_label[single_mask_num != single_mask_num] = 0
                    single_region = mask_to_rle(single_pred_label)
                    info_regions.append(single_region)
                    info_labels.append(pred_labels[idx])
            all_regions.append(info_regions)
            all_scores.append(scores)
            all_labels.append(info_labels)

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
