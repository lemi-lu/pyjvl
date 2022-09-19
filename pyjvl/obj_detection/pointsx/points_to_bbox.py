'''
Copyright (C) 2022 JABIL

'''
from abc import abstractmethod

import torch
from torch import nn

from pyjvl.core.registry import Registry


class Points2Bbox:

    @abstractmethod
    def convert(self, pts_xy):
        """
        Args:
            pts_xy: of shape (n, np, 2, ...)
        """
        pass

    def __call__(self, pts, y_first=False):
        """Converting the points set into bounding box.
            Args:
                pts: the point sets, shape (n, np * 2, ...), where np stands for num points.
                tfm_method: transform method, counld be `moment`, `minmax` and `partial_minmax`
                y_first: if y_fisrt=True, the point set is represented as
                    [y1, x1, y2, x2 ... yn, xn], otherwise the point set is
                    represented as [x1, y1, x2, y2 ... xn, yn].
            return:
                bboxes for each points set, shape (n, 4, ...), where 4 stands for [x1, y1, x2, y2].
        """

        pts_reshape = pts.view(len(pts), -1, 2, *pts.shape[2:])  # (n, np, 2, ...)

        if y_first:
            pts_y = pts_reshape[:, :, 0:1, ...]  # (n, np, 1, ...)
            pts_x = pts_reshape[:, :, 1:2, ...]  # (n, np, 1, ...)
            pts_xy = torch.cat([pts_x, pts_y], dim=2)
        else:
            pts_xy = pts_reshape

        return self.convert(pts_xy)


class MinMax(Points2Bbox):

    def convert(self, pts_xy):
        pts_x = pts_xy[:, :, 0]
        pts_y = pts_xy[:, :, 1]
        bbox_left = pts_x.min(dim=1, keepdim=True)[0]
        bbox_right = pts_x.max(dim=1, keepdim=True)[0]
        bbox_up = pts_y.min(dim=1, keepdim=True)[0]
        bbox_bottom = pts_y.max(dim=1, keepdim=True)[0]

        bbox_cx = (bbox_right + bbox_left) * 0.5
        bbox_cy = (bbox_bottom + bbox_up) * 0.5
        bbox_w = bbox_right - bbox_left
        bbox_h = bbox_bottom - bbox_up
        bbox = torch.cat([bbox_cx, bbox_cy, bbox_w, bbox_h], dim=1)
        return bbox


class PartialMinMax(Points2Bbox):

    def convert(self, pts_xy):
        pts_y = pts_xy[:, :4, 1, ...]
        pts_x = pts_xy[:, :4, 0, ...]
        bbox_left = pts_x.min(dim=1, keepdim=True)[0]
        bbox_right = pts_x.max(dim=1, keepdim=True)[0]
        bbox_up = pts_y.min(dim=1, keepdim=True)[0]
        bbox_bottom = pts_y.max(dim=1, keepdim=True)[0]

        bbox_cx = (bbox_right + bbox_left) * 0.5
        bbox_cy = (bbox_bottom + bbox_up) * 0.5
        bbox_w = bbox_right - bbox_left
        bbox_h = bbox_bottom - bbox_up
        bbox = torch.cat([bbox_cx, bbox_cy, bbox_w, bbox_h], dim=1)
        return bbox


class Moment(Points2Bbox, nn.Module):

    def __init__(self, moment_mul=0.01):
        super().__init__()
        self.moment_transfer = nn.Parameter(
            data=torch.zeros(2), requires_grad=True)
        self.moment_mul = moment_mul

    def convert(self, pts_xy):
        """(n, np, 2, ...)"""
        pts_xy_mean = pts_xy.mean(dim=1, keepdim=True)  # (n, 1, 2, ...)
        pts_xy_std = torch.std(pts_xy - pts_xy_mean, dim=1)  # (n, 2, ...)

        moment_transfer = (self.moment_transfer * self.moment_mul) + (
                self.moment_transfer.detach() * (1 - self.moment_mul))
        half_size = pts_xy_std * torch.exp(moment_transfer).view(1, 2, *[1] * len(pts_xy_std.shape[2:]))
        bbox = torch.cat([pts_xy_mean[:, 0], half_size * 2], dim=1)
        return bbox


TRANSFORM_METHODS = Registry("repoints_transform_methods")
TRANSFORM_METHODS(name="minmax", module=MinMax)
TRANSFORM_METHODS(name="partial_minmax", module=PartialMinMax)
TRANSFORM_METHODS(name="moment", module=Moment)
