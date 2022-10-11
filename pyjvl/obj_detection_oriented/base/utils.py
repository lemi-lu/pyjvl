'''
Copyright (C) 2022 JABIL

'''
import torch


def rot_box_area(rot_box):
    """Compute rotate box areas
    Args:
        rot_box: ``torch.FloatTensor`` of shape ``[n, 5]`` of format ``[x, y, w, h, a]``
    """
    if isinstance(rot_box, tuple) or isinstance(rot_box, list):
        rot_box = torch.stack(rot_box)
    return rot_box[:, 2] * rot_box[:, 3]


def points_in_rot_boxes(points, rot_boxes):
    """

    Args:
        points (torch.Tensor):  shape (n, 2), indicating (x, y).
            n means the number of predicted points.
        rot_boxes (torch.Tensor) : rotated boxes with format (x, y, w, h, angle), shape (m, 5)
    """
    from mmcv.ops.diff_iou_rotated import box2corners
    from mmcv.ops import points_in_polygons
    box_polygons = box2corners(rot_boxes.unsqueeze(0))[0].reshape(-1, 8)

    return points_in_polygons(points, box_polygons)
