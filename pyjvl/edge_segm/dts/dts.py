from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from pyjvl.core.data.dataset_info import DatasetInfo
from pyjvl.semantic_segm.unet import DynamicUnet
from pyjvl.core.utilities.region import mask_to_rle, rle_scale

from ..base.losses.balance_bce import balance_bce_mask

from torch import nn

import torch

def _dice_coeff(input, target, mask, quan, epsilon=1e-6):
    # Average of Dice coefficient for all batches, or for a single mask
    assert input.size() == target.size()

    input = input * mask
    inter = torch.dot(input.reshape(-1), target.reshape(-1))
    sets_sum = torch.sum(input) + quan
    if sets_sum.item() == 0:
        sets_sum = 2 * inter

    return (2 * inter + epsilon) / (sets_sum + epsilon)

def _loss_fn_single(outs, targets, idx=0):
    mask, quan = balance_bce_mask(targets[:, idx])
    bce_loss = nn.BCEWithLogitsLoss(weight=mask, reduction='none')

    b_loss = bce_loss(outs[:, idx], targets[:, idx])
    b_loss = torch.sum(b_loss) / quan

    dice_coeff = _dice_coeff(outs[:, idx].sigmoid(), targets[:, idx], mask > 0, quan)
    d_loss = 1.0 - dice_coeff
    return b_loss + d_loss, dice_coeff


def _loss_fn(outs, tgts, edge=True):
    if edge:
        l1, c1 = _loss_fn_single(outs, tgts, 0)
    else:
        l1, c1 = 0, 0
    l2, c2 = _loss_fn_single(outs, tgts, 1)
    return l1, l2, c1, c2


class DTS(DynamicUnet):
    """Dual Task (Edge) Segmentation model"""

    def __init__(self, data_info, task_loss_weights=None, **kwargs):
        # The real model outputs only contains 2 dim, the rest are only used as placeholders to ensure the same number as the labelset
        assert "fg" in data_info.labelset
        assert "bg" in data_info.labelset

        super().__init__(data_info, **kwargs)
        self.cri = _loss_fn
        if task_loss_weights is None:
            self.task_loss_weights = [1, 1]
        else:
            self.task_loss_weights = task_loss_weights

        self.edge_task = "edge" in self.labelset

        self.cls2idx = {lbl: idx for idx, lbl in enumerate(self.labelset)}

    def to_target_format(self, images, targets):
        device = images.device
        bs, in_channel, img_h, img_w = images.shape

        masks = torch.ones((bs, 2, img_h, img_w),
                           dtype=torch.float32, device=device) * 2

        for i, target in enumerate(targets):
            tmp_mask = target.to_mask(self.labelset, (img_h, img_w))
            edge_mask = masks[i, 0]
            fb_mask = masks[i, 1]

            if "edge" in self.cls2idx:
                edge_mask[tmp_mask == self.cls2idx["edge"]] = 1
                edge_mask[(tmp_mask == self.cls2idx["fg"]) | (tmp_mask == self.cls2idx["bg"])] = 0

            fb_mask[tmp_mask == self.cls2idx["fg"]] = 1
            fb_mask[tmp_mask == self.cls2idx["bg"]] = 0

            masks[i, 0] = edge_mask
            masks[i, 1] = fb_mask

        return masks

    def _step(self, batch, batch_nb):
        images, targets = self._get_batch(batch)
        h, w = images.shape[2:]
        # Check that image dimensions are divisible by 32,
        assert h % 32 == 0 and w % 32 == 0

        true_masks = self.to_target_format(images, targets)
        masks_pred = self.forward(images)

        l1, l2, c1, c2 = self.cri(masks_pred, true_masks, self.edge_task)
        loss = l1 * self.task_loss_weights[0] + l2 * self.task_loss_weights[1]
        log_dict = {"loss": loss,
                    "dice_score": (c1 * self.task_loss_weights[0] / sum(self.task_loss_weights)
                                   + c2 * self.task_loss_weights[1] / sum(self.task_loss_weights))}
        return log_dict

    def training_step(self, batch, batch_nb):
        log_dict = self._step(batch, batch_nb)
        self.log_dict({"train_" + k: v.item() for k, v in log_dict.items()},
                      on_epoch=True,
                      prog_bar=True,
                      batch_size=len(batch))
        return log_dict

    def validation_step(self, batch, batch_nb):
        log_dict = self._step(batch, batch_nb)
        self.log_dict({"valid_" + k: v.item() for k, v in log_dict.items()},
                      on_epoch=True,
                      prog_bar=True,
                      batch_size=len(batch))

    def predict(self, x, img_sizes, area_threshold=30, width_threshold=0, height_threshold=0, mask_tfm=None,
                to_rle=True):
        """Inference method. Switch model to `eval` mode, call `.forward(x)` with `torch.no_grad()`
        Args:
            x: 4D torch tensor with shape (batch_size, channels, height, width)
            img_sizes: The width and height of the original image
            area_threshold: Float, filter mask region by setting area threshold.
            width_threshold: Float, filter mask region by setting width threshold.
            height_threshold: Float, filter mask region by setting height threshold.
            mask_tfm: If there is a data transform, it needs to be done
            to_rle: Should the mask to be convert to regions. Defualt True.

        Return:
            outputs: [{
                    "regions" (Optional): if `to_rle==True`, the mask will convert to regions.
                    "labels": ["edge", "fg"]
                    "scores": [0.8, 0.7]
                    "masks": [edge_mask, fb_mask]
                },...]
        """
        x = x.to(self.device)
        outputs = self.forward(x)  # [B, 2, ih, iw]
        input_sizes = [x.shape[-2:]] * x.shape[0]
        outputs = outputs.permute(0, 2, 3, 1).cpu().numpy()  # [B, ih, ih, 2]

        results = []
        for output, input_size, img_size in zip(outputs, input_sizes, img_sizes):
            edge = output[..., 0]
            fb = output[..., 1]

            edge_mask = edge > 0.5
            edge_score = 0 if np.count_nonzero(edge_mask) == 0 else (edge_mask * edge).sum() / np.count_nonzero(edge_mask)
            fb_mask = fb > 0.5
            fb_score = 0 if np.count_nonzero(fb_mask) == 0 else (fb_mask * fb).sum() / np.count_nonzero(fb_mask)

            edge_mask = (edge_mask * 255).astype(np.uint8)
            fb_mask = (fb_mask * 255).astype(np.uint8)

            if mask_tfm is not None:
                edge_mask = mask_tfm(edge_mask, input_size, img_size)
                fb_mask = mask_tfm(fb_mask, input_size, img_size)
            else:
                _h_scale_ratio = img_size[0] / input_size[0]
                _w_scale_ratio = img_size[1] / input_size[1]
                edge_mask = cv2.resize(edge_mask, (img_size[1], img_size[0]))
                fb_mask = cv2.resize(fb_mask, (img_size[1], img_size[0]))

            result = {
                "masks": [edge_mask, fb_mask],
                "scores": [edge_score, fb_score],
                "labels": ["edge", "fg"]
            }

            if to_rle:
                result["regions"] = [mask_to_rle(edge_mask), mask_to_rle(fb_mask)]
            results.append(result)

        return results

    def _get_batch(self, batch):
        if len(batch) == 1:
            images, targets = [], []
            for batch_i in batch:
                bx, by = batch_i
                images.append(bx)
                targets += by
            images = torch.cat(images, dim=0)
        else:
            images, targets = batch
        return images, targets
