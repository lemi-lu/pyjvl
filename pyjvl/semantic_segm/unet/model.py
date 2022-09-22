"""
Copyright (C) 2022 JABIL
"""
import numpy as np
from tqdm import auto
from copy import deepcopy
from skimage import measure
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
from pyjvl.core.data.label_info import SemanticSegmLabelInfo
from pyjvl.semantic_segm.core.model import SegmentationModel
from pyjvl.semantic_segm.core.losses import dice_loss, multiclass_dice_coeff, dice_coeff


class UNet(SegmentationModel):
    backbones: Registry = UNET_BACKBONES

    def __init__(self,
                 data_info: DatasetInfo,
                 encoder_name: str = "resnet18",
                 encoder_depth: int = 5,
                 encoder_weights: Optional[str] = "imagenet",
                 decoder_use_batchnorm: bool = True,
                 decoder_channels: List[int] = (256, 128, 64, 32, 16),
                 decoder_attention_type: Optional[str] = None,
                 in_channels: int = 3,
                 activation: Optional[Union[str, callable]] = None,
                 learning_rate: float = '1e-4',
                 optimizer: str = "AdamW",
                 lr_scheduler: Union[str, Callable] = None,
                 metrics=None,
                 ):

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
                                                                     weights=encoder_weights)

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
            activation=activation,
            kernel_size=3,
        )

        self.name = "u-{}".format(encoder_name)
        self.initialize()
        self.criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(self.parameters(), lr=learning_rate, weight_decay=1e-3)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=2)  # goal: maximize Dice score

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
                      prog_bar=True)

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
                      prog_bar=True)

        return {
            "dice_score": dice_score,
        }

    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=self.hparams.learning_rate, betas=(
            0.9, 0.999), weight_decay=0.001)
        # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=2)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
        return [optimizer], [scheduler]

    def predict(self, x, img_sizes, mask_threshold=0.5, area_threshold=3, mask_tfm=None):
        """Inference method. Switch model to `eval` mode, call `.forward(x)` with `torch.no_grad()`
        Args:
            x: 4D torch tensor with shape (batch_size, channels, height, width)
            img_sizes: The width and height of the original image
            mask_threshold: filter mask by setting threshold
            area_threshold: filter mask region by setting threshold
            mask_tfm: If there is a data transform, it needs to be done
        Return:
            prediction: 4D torch tensor with shape (batch_size, classes, height, width)
        """
        outputs = self.forward(x)
        input_sizes = [x.shape[-2:]] * x.shape[0]
        return UNet.post_processing(outputs,
                                    input_sizes=input_sizes,
                                    img_sizes=img_sizes,
                                    classes=self.labelset,
                                    mask_threshold=mask_threshold,
                                    area_threshold=area_threshold,
                                    mask_tfm=mask_tfm)

    @classmethod
    def post_processing(cls, output, input_sizes, img_sizes, classes, mask_threshold=0.5, area_threshold=3,
                        mask_tfm=None):
        """
        Args:
            output: output from model
            input_sizes: List[Tuple(int, int)], model's input image sizes
            img_sizes: List[Tuple(int, int, int)] ,real image's size
            classes: List[str], labelset of model/dataset.
            mask_threshold: Float, filter mask by setting threshold.
            area_threshold: Float, filter mask region by setting threshold.
            mask_tfm: Callable, a function to convert model's masks output, example: `fn(mask, input_size, image_size)

        Return:
            outputs: [{
                    "regions": all_regions[i], # regions output format is : [[xs1, xe1, y1], [xs2, xe2, y2], ....]
                    "labels": all_labels[i],  # labels output format is : ['defect', 'defect', ...]
                    "scores": all_scores[i],  # scores output format is : [0.8, 0.7, ...]
                },...]
        """

        def pixelcount(regionmask):
            return np.sum(regionmask)

        all_regions = []
        all_scores = []
        all_labels = []
        prob_mask = F.softmax(output, dim=1).float()

        # The result of each image prediction is converted to mask image
        for pred_score, input_size, img_size in zip(prob_mask, input_sizes, img_sizes):
            pred_mask = F.one_hot(pred_score.argmax(dim=0), len(classes)).permute(2, 0, 1).numpy()
            # Converts the score and mask to the specified format
            tmp_h, tmp_w = input_size
            tmp_masks = torch.zeros((tmp_h, tmp_w), dtype=torch.float32)
            tmp_scores = torch.zeros((tmp_h, tmp_w), dtype=torch.float32)
            print(pred_mask.shape)
            for idx, pre_mask in enumerate(pred_mask):
                print(idx)
                s_index = np.argwhere(pre_mask == 1)
                print(s_index)
                for idx_x, idx_y in s_index:
                    tmp_masks[idx_x][idx_y] = idx
                    tmp_scores[idx_x][idx_y] = prob_mask[idx][idx_x][idx_y]
            pred_score = tmp_scores
            pred_mask = tmp_masks
            if mask_tfm:
                pred_mask = mask_tfm(pred_mask, input_size, img_size)

            # get label connected regions of an integer array.
            label, region_num = measure.label(pred_mask, background=0, return_num=True, connectivity=2)
            # get measure properties of labeled image regions.
            region_props = measure.regionprops(label, extra_properties=(pixelcount,))
            # Find the area of each region
            regions_area = [region_prop.pixelcount for region_prop in region_props]
            for idx, region in enumerate(regions_area):
                if region < area_threshold:
                    # Filter out the region area less than the region area
                    label[label == idx] = 0
                    region_num = region_num - 1

            mask = np.array(np.squeeze(label), dtype=np.uint8)
            # Constructing a fake labelset and converting mask format
            fake_labelset = [classes[-1] for _ in range(region_num+1)]
            info = SemanticSegmLabelInfo().from_mask(mask, fake_labelset)
            # add score
            scores = []
            pred_score = np.squeeze(pred_score)
            for idx in range(1, region_num+1):
                index_list = np.squeeze(np.argwhere(mask == idx))
                tmp_scores = [pred_score[1:, single_index[0], single_index[1]] for single_index in index_list]
                scores.append(np.mean(tmp_scores))

            all_regions.append(info['regions'])
            all_scores.append(scores)
            all_labels.append(info['labels'])

        # return all_regions, all_scores, all_labels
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

        # Create a dataset which all data belong to test.
        tmp_dataset = deepcopy(dataset)
        for info in tmp_dataset.infos:
            info.split_type = "val"

        dm = tmp_dataset.to_data_module(bs, num_workers=num_workers)

        predict_outputs = self._predict_dataloader(dm.val_dataloader(),
                                                   **kwargs)

        new_infos = []
        for info, po in zip(dataset.infos, predict_outputs):
            po_info = deepcopy(info)
            po_info.update(po)
            new_infos.append(po_info)
        dataset.predict_infos = new_infos
        return dataset
