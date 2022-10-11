'''
Copyright (C) 2022 JABIL

'''
import torch
from torch import nn


def xy_wh_r_2_xy_sigma(xywhr):
    """Convert oriented bounding box to 2-D Gaussian distribution.

    Args:
        xywhr (torch.Tensor): rbboxes with format (x, y, w, h, angle), shape (n, 5).

    Returns:
        xy (torch.Tensor): center point of 2-D Gaussian distribution with shape (n, 2)
        sigma (torch.Tensor): covariance matrix of 2-D Gaussian distribution with shape (n, 2, 2)

    """

    _shape = xywhr.shape
    xy = xywhr[..., :2]
    wh = xywhr[..., 2:4].clamp(min=1e-7, max=1e7).reshape(-1, 2)
    r = xywhr[..., -1]
    cos_r = torch.cos(r)
    sin_r = torch.sin(r)
    R = torch.stack([cos_r, -sin_r,
                     sin_r, cos_r], dim=-1).reshape(-1, 2, 2)
    S = 0.5 * torch.diag_embed(wh)

    sigma = R.bmm(S.square()).bmm(R.permute(0, 2, 1)).reshape(_shape[:-1] + (2, 2))

    return xy, sigma


def kfiou_loss(pred, target, expand_strides=None, gain=None, mode="linear", beta=1 / 9., eps=1e-6):
    """ 'Kalman filter' IoU loss.
    Args:
        pred (torch.Tensor): Predicted bboxes.
        target (torch.Tensor): Corresponding gt bboxes.
        expand_strides (torch.Tensor): Each point's expand stride.
        mode (str): The function applied to distance. Defaults to None.
        beta (float): Defaults to 1.0/9.0.
        eps (float): Defaults to 1e-6.

    Returns:
        loss (torch.Tensor)

    """
    assert mode in ["linear", "log", "exp", "square"]
    xy_p = pred[:, :2]
    xy_t = target[:, :2]
    _, Sigma_p = xy_wh_r_2_xy_sigma(pred)
    _, Sigma_t = xy_wh_r_2_xy_sigma(target)

    # Smooth-L1 norm
    diff = torch.abs(xy_p - xy_t)
    if expand_strides is not None:
        diff = diff / expand_strides[:, None]
    xy_loss = torch.where(diff < beta, 0.5 * diff * diff / beta,
                          diff - 0.5 * beta).sum(dim=-1)
    Vb_p = 4 * Sigma_p.det().sqrt()
    Vb_t = 4 * Sigma_t.det().sqrt()
    K = Sigma_p.bmm((Sigma_p + Sigma_t).inverse())
    Sigma = Sigma_p - K.bmm(Sigma_p)
    Vb = 4 * Sigma.det().sqrt()
    Vb = torch.where(torch.isnan(Vb), torch.full_like(Vb, 0), Vb)
    KFIoU = Vb / (Vb_p + Vb_t - Vb + eps)
    if gain is not None:
        assert KFIoU.shape == gain.shape
        KFIoU = KFIoU * gain

    if mode == 'log':
        kf_loss = -torch.log(KFIoU + eps)
    elif mode == 'exp':
        kf_loss = torch.exp(1 - KFIoU) - 1
    elif mode == "square":
        kf_loss = 1 - KFIoU ** 2
    else:
        kf_loss = 1 - KFIoU

    loss = (xy_loss + kf_loss).clamp(0)

    return loss


class KFIOULoss(nn.Module):

    def __init__(self, mode="square",
                 reduction="mean",
                 beta=1 / 9.,
                 eps=1e-6
                 ):
        super().__init__()
        self.mode = mode
        self.reduction = reduction
        self.eps = eps
        self.beta = beta

    def forward(self, pred, target, expand_strides=None, gain=None):
        loss = kfiou_loss(pred, target, expand_strides, gain, self.mode, self.beta, self.eps)
        if self.reduction == "mean":
            loss = loss.mean()
        elif self.reduction == "sum":
            loss = loss.sum()
        return loss
