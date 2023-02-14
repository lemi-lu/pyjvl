'''
Copyright (C) 2022 JABIL

'''
__all__ = ['scale_to_real', 'real_to_scale', 'ltwh_to_xywh', 'xywh_to_ltwh', 'ltwh_to_ltrb', 'ltrb_to_ltwh',
           'ltrb_to_xywh', 'xywh_to_ltrb', 'rot_box_to_polygon', 'polygon_to_rot_box', 'rot_box_to_ltrb',
           'rot_boxes_to_kps', 'kps_to_rot_boxes', 'calc_box_iou', 'calc_rot_box_iou']

import numpy as np
import torch
import cv2
import math


def scale_to_real(box, img_shape):
    '''
    transform coordinator from 0~1 to real coordinator
    support box, rot_box or polygon
    support box: xywh, ltrb, ltwh likes [a, b, c, d]
    support rot_box xywht, ltrbt, ltwht likes [a, b, c, d, angle]
    support polygon [(x1,y1),(x2,y2), ...]
    Data Type support int, float, np.ndarray, torch.tensor
    img_shape should be a tuple of nonzero value likes (img_width, img_height)
    '''
    real_w = img_shape[1]
    real_h = img_shape[0]
    if type(box[0]) in [float, int]:
        if len(box) == 4:
            return [box[0] * real_w, box[1] * real_h, box[2] * real_w, box[3] * real_h]
        else:
            return [box[0] * real_w, box[1] * real_h, box[2] * real_w, box[3] * real_h, box[4]]
    elif type(box[0]).__module__ == 'numpy' and type(box[0]) is not np.ndarray:
        if len(box) == 4:
            return (np.array([real_w, real_h, real_w, real_h]) * box).tolist()
        else:
            return (np.array([real_w, real_h, real_w, real_h, 1]) * box).tolist()
    elif type(box[0]).__module__ == 'torch' and box[0].dim() == 0:
        if len(box) == 4:
            return (torch.Tensor([real_w, real_h, real_w, real_h]) * box).tolist()
        else:
            return (torch.Tensor([real_w, real_h, real_w, real_h, 1]) * box).tolist()
    else:
        polygon = box
        if type(polygon[0]) in [tuple, list]:
            new_polygon = []
            for point in polygon:
                new_point = [point[0] * real_w, point[1] * real_h]
                new_polygon.append(new_point)
        elif type(polygon[0]) is np.ndarray:
            new_polygon = []
            for point in polygon:
                new_point = point * np.array([real_w, real_h])
                new_polygon.append(new_point)
            new_polygon = np.array(new_polygon)
        elif type(polygon[0]).__module__ == 'torch' and polygon[0].dim() == 1:
            new_polygon = []
            for point in polygon:
                new_point = point * torch.tensor([real_w, real_h])
                new_polygon.append(new_point[None, :])
            new_polygon = torch.cat(new_polygon, dim=0)
        else:
            raise ValueError('Unknown data type')
        return new_polygon


def real_to_scale(box, img_shape):
    '''
    transform coordinator from real coordinator to 0~1
    support box, rot_box or polygon
    support box: xywh, ltrb, ltwh likes [a, b, c, d]
    support rot_box xywht, ltrbt, ltwht likes [a, b, c, d, angle]
    support polygon [(x1,y1),(x2,y2), ...]
    Data Type support int, float, np.ndarray, torch.tensor
    img_shape should be a tuple of nonzero value likes (img_width, img_height)
    '''
    real_w = 1 / img_shape[0]
    real_h = 1 / img_shape[1]
    new_box = scale_to_real(box, (real_w, real_h))
    return new_box


def rot_box_to_polygon(rot_box, flag=True):
    '''
    transform rot_box to polygon
    '''
    polygon = []
    center = np.array([rot_box[0], rot_box[1]])
    wh = np.array([rot_box[2], rot_box[3]])
    angle = math.radians(rot_box[4])
    rot_mat = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    point_list = []
    for i in [-1, 1]:
        if i == -1:
            j_list = [-1, 1]
        else:
            j_list = [1, -1]
        for j in j_list:
            scale = np.array([i, j])
            point = scale * wh / 2 + center
            point_list.append(point)
    point_list = np.array(point_list)
    new_point_list = (point_list - center) @ rot_mat + center
    for point in new_point_list:
        polygon.append(tuple(point))
    if flag:
        x, y, w, h, r = rot_box
        rad = math.radians(r)
        p0x = x + 0.5 * w * math.cos(rad - 0.02)
        p0y = y - 0.5 * w * math.sin(rad - 0.02)
        p1x = x + 0.5 * 1.04 * w * math.cos(rad)
        p1y = y - 0.5 * 1.04 * w * math.sin(rad)
        p2x = x + 0.5 * w * math.cos(rad + 0.02)
        p2y = y - 0.5 * w * math.sin(rad + 0.02)
        direct_points = [(p0x, p0y), (p1x, p1y), (p2x, p2y)]
        polygon = polygon[:3] + direct_points + polygon[3:]
    return polygon


def rot_box_to_ltrb(rot_box):
    polygon = []
    center = np.array([rot_box[0], rot_box[1]])
    wh = np.array([rot_box[2], rot_box[3]])
    angle = math.radians(rot_box[4])
    rot_mat = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    point_list = []
    for i in [-1, 1]:
        if i == -1:
            j_list = [-1, 1]
        else:
            j_list = [1, -1]
        for j in j_list:
            scale = np.array([i, j])
            point = scale * wh / 2 + center
            point_list.append(point)
    point_list = np.array(point_list)
    point_list = np.array(point_list)
    new_point_list = (point_list - center) @ rot_mat + center
    lt = np.min(new_point_list, axis=0)
    rb = np.max(new_point_list, axis=0)
    return list(lt) + list(rb)


def polygon_to_rot_box(polygon):
    '''
    transform polygon to rot_box
    '''
    raise NotImplementedError


def rot_box_to_kps(rot_box):
    x, y, w, h, r = rot_box
    rad = math.radians(r)
    p1x = x + 0.5 * w * math.cos(rad)
    p1y = y - 0.5 * w * math.sin(rad)

    rad = math.radians(90 - r)
    p2x = x + 0.5 * h * math.cos(rad)
    p2y = y + 0.5 * h * math.sin(rad)
    pts = [(x, y), (p1x, p1y), (p2x, p2y)]
    return pts


def kps_to_rot_box(kps):
    x, y = kps[0]
    p1x, p1y = kps[1]
    w = 2 * math.dist(kps[0], kps[1])
    h = 2 * math.dist(kps[0], kps[2])
    rad = -math.atan2(p1y - y, p1x - x)
    r = math.degrees(rad)
    return (x, y, w, h, r)


def rot_boxes_to_kps(rot_boxes):
    kps = []
    for rot_box in rot_boxes:
        kps += rot_box_to_kps(rot_box)
    return kps


def kps_to_rot_boxes(kps, image_shape):
    '''
    out:
        rot_boxes (list of rot_box): rot_box is None if center point
                             out of image
    '''
    kps = np.array(kps).reshape(-1, 3, 2)
    rot_boxes = []
    img_h, img_w = image_shape[:2]
    for _kps in kps:
        rot_box = kps_to_rot_box(_kps)
        x, y = rot_box[:2]
        if x < 0 or y < 0 or x >= img_w or y >= img_h:
            rot_box = None
        rot_boxes.append(rot_box)
    return rot_boxes


def ltwh_to_xywh(box):
    '''
    [left, top, width, height] to [center_x, center_y, width, height]
    '''
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    return [x, y, box[2], box[3]]


def xywh_to_ltwh(box):
    '''
    [center_x, center_y, width, height] to [left, top, width, height]
    '''
    l = box[0] - box[2] / 2
    t = box[1] + box[3] / 2
    return [l, t, box[2], box[3]]


def ltwh_to_ltrb(box):
    '''
    [left, top, width, height] to [left, top, right, bottom]
    '''
    r = box[0] + box[2]
    b = box[1] + box[3]
    return [box[0], box[1], r, b]


def ltrb_to_ltwh(box):
    '''
    [left, top, right, bottom] to [left, top, width, height]
    '''
    w = box[2] - box[0]
    h = box[3] - box[1]
    return [box[0], box[1], w, h]


def ltrb_to_xywh(box):
    '''
    [left, top, right, bottom] to [center_x, center_y, width, height]
    '''
    x = (box[2] + box[0]) / 2
    y = (box[3] + box[1]) / 2
    w = box[2] - box[0]
    h = box[3] - box[1]
    return [x, y, w, h]


def xywh_to_ltrb(box):
    '''
    [center_x, center_y, width, height] to [left, top, right, bottom]
    '''
    l = box[0] - box[2] / 2
    t = box[1] - box[3] / 2
    r = box[0] + box[2] / 2
    b = box[1] + box[3] / 2
    return [l, t, r, b]


def calc_box_iou(box1, box2):
    x1, y1, x2, y2 = box1[0], box1[1], box1[2], box1[3]
    a1, b1, a2, b2 = box2[0], box2[1], box2[2], box2[3]
    x_inter1 = max(x1, a1)
    y_inter1 = max(y1, b1)
    x_inter2 = min(x2, a2)
    y_inter2 = min(y2, b2)
    width = x_inter2 - x_inter1
    height = y_inter2 - y_inter1
    inter = max(0, width * height)
    sbox1 = (x2 - x1) * (y2 - y1)
    sbox2 = (a2 - a1) * (b2 - b1)
    union = sbox1 + sbox2 - inter
    iou = 0
    if union != 0:
        iou = inter / union
    return iou


def calc_rot_box_iou(rot_box1, rot_box2):
    area1 = rot_box1[2] * rot_box1[3]
    area2 = rot_box2[2] * rot_box2[3]
    iou = 0
    r1 = ((rot_box1[0], rot_box1[1]), (rot_box1[2], rot_box1[3]), rot_box1[4])
    r2 = ((rot_box2[0], rot_box2[1]), (rot_box2[2], rot_box2[3]), rot_box2[4])
    int_pts = cv2.rotatedRectangleIntersection(r1, r2)[1]
    if int_pts is not None:
        order_pts = cv2.convexHull(int_pts, returnPoints=True)
        int_area = cv2.contourArea(order_pts)
        iou = int_area * 1.0 / (area1 + area2 - int_area + 1e-12)
    else:
        iou = 0
    return iou
