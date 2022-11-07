'''
Copyright (C) 2022 JABIL

'''
import numpy as np
import torch


def norm_angle(angle, angle_range=None):
    """Limit the range of angles. in radian.

    Args:
        angle (ndarray): shape(n, ).
        angle_range (Str): angle representations.

    Returns:
        angle (ndarray): shape (n, ).
    """
    if angle_range == 'oc':
        return angle
    elif angle_range == 'le135':
        return (angle + np.pi / 4) % np.pi - np.pi / 4  # [-pi/4, 3*pi/4)
    elif angle_range in ['le90', 'le']:
        return (angle + np.pi / 2) % np.pi - np.pi / 2  # [-pi/2, pi/2)
    else:
        return (angle + np.pi) % (2 * np.pi) - np.pi  # [-pi, pi)


def batch_dl_to_le(rbbox):
    """Change angle representation from CW:[-pi, pi) to CW:[-pi / 2, pi / 2)."""
    rbbox = rbbox.clone()
    angle_in_le = rbbox[:, -1]
    bbox = rbbox[:, :4]
    less_mask = angle_in_le < -np.pi / 2.
    greater_mask = angle_in_le >= np.pi / 2.
    angle_in_le[less_mask] = angle_in_le[less_mask] + np.pi / 2.
    angle_in_le[greater_mask] = angle_in_le[greater_mask] - np.pi / 2.
    change_mask = less_mask | greater_mask
    bbox[change_mask] = torch.cat([bbox[change_mask][:, :2],
                                   bbox[change_mask][:, 3:4],
                                   bbox[change_mask][:, 2:3]], dim=1)
    return torch.cat([bbox[:, :4], angle_in_le[:, None]], dim=-1)


def batch_le_to_oc_new(rbbox):
    """Change angle representation from CW:[-pi / 2, pi / 2). to CW:[0, np.pi /2.)."""
    rbbox = rbbox.clone()
    angle_in_le = rbbox[:, -1]
    bbox = rbbox[:, :4]
    mask = (angle_in_le < 0) | (angle_in_le > np.pi / 2.)
    angle_in_le[mask] = angle_in_le[mask] + np.pi / 2.
    bbox[mask] = torch.cat([bbox[mask][:, :2], bbox[mask][:, 3:4], bbox[mask][:, 2:3]], dim=1)
    return torch.cat([bbox[:, :4], angle_in_le[:, None]], dim=-1)


def batch_dl_to_oc_new(rbbox):
    """Change angle representation from CCW:[-pi, pi) to CW:[0, np.pi /2.)."""
    return batch_le_to_oc_new(batch_dl_to_le(rbbox))


#@torch.jit.script
def batch_ccw_to_cw(rbbox):
    """change angle representation from CCW to CW """
    return rbbox * torch.tensor([[1.0, 1.0, 1.0, 1.0, -1.0]], dtype=rbbox.dtype, device=rbbox.device)


def _poly2obb_np_along_length(poly, angle_range=None):
    """Convert polygons to oriented bounding boxes.

        Args:
            polys (ndarray): [x0,y0,x1,y1,x2,y2,x3,y3]

        Returns:
            obbs (ndarray): [x_ctr,y_ctr,w,h,angle]
        """
    poly = np.array(poly[:8], dtype=np.float32)
    pt1 = (poly[0], poly[1])
    pt2 = (poly[2], poly[3])
    pt3 = (poly[4], poly[5])
    pt4 = (poly[6], poly[7])
    edge1 = np.sqrt((pt1[0] - pt2[0]) * (pt1[0] - pt2[0]) + (pt1[1] - pt2[1]) *
                    (pt1[1] - pt2[1]))
    edge2 = np.sqrt((pt2[0] - pt3[0]) * (pt2[0] - pt3[0]) + (pt2[1] - pt3[1]) *
                    (pt2[1] - pt3[1]))
    if edge1 < 2 or edge2 < 2:
        return
    width = max(edge1, edge2)
    height = min(edge1, edge2)
    angle = 0
    if edge1 > edge2:
        angle = np.arctan2(float(pt2[1] - pt1[1]), float(pt2[0] - pt1[0]))
    elif edge2 >= edge1:
        angle = np.arctan2(float(pt4[1] - pt1[1]), float(pt4[0] - pt1[0]))
    angle = norm_angle(angle, angle_range)
    x_ctr = float(pt1[0] + pt3[0]) / 2
    y_ctr = float(pt1[1] + pt3[1]) / 2
    return x_ctr, y_ctr, width, height, angle


def poly2obb_np_dl(poly):
    """Convert polygons to oriented bounding boxes.

    Args:
        polys (ndarray): [x0,y0,x1,y1,x2,y2,x3,y3]

    Returns:
        obbs (ndarray): [x_ctr,y_ctr,w,h,angle]
    """
    return _poly2obb_np_along_length(poly, None)


def poly2obb_np_le135(poly):
    return _poly2obb_np_along_length(poly, "le135")
