'''
Copyright (C) 2022 JABIL

'''
__all__ = ['scale_to_real', 'real_to_scale', 'ltwh_to_xywh', 'xywh_to_ltwh', 'ltwh_to_ltrb', 'ltrb_to_ltwh',
           'ltrb_to_xywh', 'xywh_to_ltrb']


def scale_to_real(box, img_shape):
    real_w = img_shape[1]
    real_h = img_shape[0]
    return [box[0] * real_w, box[1] * real_h, box[2] * real_w, box[3] * real_h]


def real_to_scale(box, img_shape):
    real_w = img_shape[1]
    real_h = img_shape[0]
    return [box[0] / real_w, box[1] / real_h, box[2] / real_w, box[3] / real_h]


def ltwh_to_xywh(box):
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    return [x, y, box[2], box[3]]


def xywh_to_ltwh(box):
    l = box[0] - box[2] / 2
    t = box[1] + box[3] / 2
    return [l, t, box[2], box[3]]


def ltwh_to_ltrb(box):
    r = box[0] + box[2]
    b = box[1] + box[3]
    return [box[0], box[1], r, b]


def ltrb_to_ltwh(box):
    w = box[2] - box[0]
    h = box[3] - box[1]
    return [box[0], box[1], w, h]


def ltrb_to_xywh(box):
    x = (box[2] + box[0]) / 2
    y = (box[3] + box[1]) / 2
    w = box[2] - box[0]
    h = box[3] - box[1]
    return [x, y, w, h]


def xywh_to_ltrb(box):
    l = box[0] - box[2] / 2
    t = box[1] - box[3] / 2
    r = box[0] + box[2] / 2
    b = box[1] + box[3] / 2
    return [l, t, r, b]
