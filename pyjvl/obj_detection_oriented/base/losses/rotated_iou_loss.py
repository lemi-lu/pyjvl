'''
Copyright (C) 2022 JABIL

'''
import torch
from torch import nn
from ..diff_iou_rotate import diff_iou_rotated_2d

def rotated_iou_loss(pred, target, gain=None, mode='log', eps=1e-6):
    """Rotated IOU loss.

    Computing the IouU Loss between a set of predicted rbboxs and target rbboxes.
    The loss is calculated as negative log of IoU as default.

    Args:
        pred (torch.Tensor): Predicted bboxes of format (x, y, h, w, angle), shape (n, 5).
        target (torch.Tensor): Corresponding gt bboxes, shape (n, 5).
        mode (str):  Loss scaling mode, available mode include `linear`, `square` and `log`.
            Default: `log`
        eps (float): Eps to avoid log(0).

    """

    assert mode in ["linear", "square", "log"]

    ious = diff_iou_rotated_2d(pred.unsqueeze(0), target.unsqueeze(0))
    ious = ious.squeeze(0).clamp(min=eps)
    if gain is not None:
        assert ious.shape == gain.shape
        ious = ious * gain

    if mode == "linear":
        loss = 1 - ious
    elif mode == "square":
        loss = 1 - ious ** 2
    elif mode == 'log':
        loss = -ious.log()
    else:
        raise NotImplementedError
    return loss


class RotatedIoULoss(nn.Module):

    def __init__(self, reduction='mean', mode='square', eps=1e-6):
        super().__init__()
        assert mode in ["linear", "square", "log"]
        self.mode = mode
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred, target, gain=None):
        loss = rotated_iou_loss(pred, target, gain, self.mode, self.eps)
        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        return loss
