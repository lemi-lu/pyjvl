'''
Copyright (C) 2022 JABIL

'''
__all__ = ['scale_to_real', 'real_to_scale', 'ltwh_to_xywh', 'xywh_to_ltwh', 'ltwh_to_ltrb', 'ltrb_to_ltwh',
           'ltrb_to_xywh', 'xywh_to_ltrb', 'rot_box_to_polygon', 'polygon_to_rot_box', 'calc_box_iou', 'calc_rot_box_iou']

import numpy as np
import math


def scale_to_real(box, img_shape):
    '''
    box or rot_box coordinate from 0~1 to 0~max_pixel
    or polygon from 0~1 to 0~max_pixel
    '''
    real_w = img_shape[1]
    real_h = img_shape[0]
    if type(box[0]) in [float, int]:
        if len(box) == 4:
            return [box[0] * real_w, box[1] * real_h, box[2] * real_w, box[3] * real_h]
        else:
            return [box[0] * real_w, box[1] * real_h, box[2] * real_w, box[3] * real_h, box[4]]
    else:
        polygon = box
        new_polygon = []
        for point in polygon:
            new_point = [point[0] * real_w, point[1] * real_h]
            new_polygon.append(new_point)
        return new_polygon


def real_to_scale(box, img_shape):
    '''
    box or rot_box coordinate from 0~max_pixel to 0~1
    or polygon from 0~max_pixel to 0~1
    '''
    real_w = img_shape[1]
    real_h = img_shape[0]
    if type(box[0]) in [float, int]:
        if len(box) == 4:
            return [box[0] / real_w, box[1] / real_h, box[2] / real_w, box[3] / real_h]
        else:
            return [box[0] / real_w, box[1] / real_h, box[2] / real_w, box[3] / real_h, box[4]]
    else:
        polygon = box
        new_polygon = []
        for point in polygon:
            new_point = (point[0] / real_w, point[1] / real_h)
            new_polygon.append(new_point)
        return new_polygon


def rot_box_to_polygon(rot_box):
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
    return polygon


def polygon_to_rot_box(polygon):
    '''
    transform polygon to rot_box
    '''
    raise NotImplementedError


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
    inter = width * height
    sbox1 = (x2 - x1) * (y2 - y1)
    sbox2 = (a2 - a1) * (b2 - b1)
    union = sbox1 + sbox2 - inter
    iou = inter / union
    return iou

def calc_rot_box_iou(rot_box1, rot_box2):
    # TODO
    return 1