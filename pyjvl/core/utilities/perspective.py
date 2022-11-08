'''
Copyright (C) 2022 JABIL

'''
from .box import rot_box_to_polygon
import numpy as np
import cv2

__all__ = ['Perspective']


class Perspective:
    def __init__(self, rot_box):
        '''
        do perspective
        '''
        self.rot_box = rot_box
        left_top, left_bottom, right_bottom, right_top = rot_box_to_polygon(self.rot_box, flag=False)
        centre_x, centre_y, self.dst_w, self.dst_h, angle = self.rot_box
        self.dst_h, self.dst_w = int(self.dst_h), int(self.dst_w)
        pts1 = np.array([left_top, right_top, left_bottom, right_bottom], dtype=np.float32)
        pts2 = np.float32([[0, 0], [self.dst_w, 0], [0, self.dst_h], [self.dst_w, self.dst_h]])
        self.m = cv2.getPerspectiveTransform(pts1, pts2)
        self.inv_m = cv2.getPerspectiveTransform(pts2, pts1)

    def tfm_img(self, img):
        '''
        In:
            img (np.ndarray)
        Out:
            img (np.ndarray)
        '''
        return cv2.warpPerspective(img, self.m, (self.dst_w, self.dst_h))

    def tfm_pts(self, pts, invert=False):
        '''
        In:
            pts: [(x, y), (x, y), ...]
            invert: True: convert from dst to src
                    False: convert from src to dst
        Out:
            pts [(x, y), (x, y), ...]
        '''
        m = self.inv_m if invert else self.m
        pts = np.array(pts).reshape(-1, 2)
        u = pts[:, 0]
        v = pts[:, 1]
        c = m.flatten()
        den = c[6] * u + c[7] * v + 1.0
        x = (c[0] * u + c[1] * v + c[2]) / den
        y = (c[3] * u + c[4] * v + c[5]) / den
        pts[:, 0] = x
        pts[:, 1] = y
        return pts.ravel().tolist()

    def tfm_box(self, box, invert=False):
        l, t, r, b = box
        lt = self.tfm_pts((l, t), invert)
        lb = self.tfm_pts((l, b), invert)
        rt = self.tfm_pts((r, t), invert)
        rb = self.tfm_pts((r, b), invert)
        tfm_l = min([lt[0], lb[0], rt[0], rb[0]])
        tfm_t = min([lt[1], lb[1], rt[1], rb[1]])
        tfm_r = max([lt[0], lb[0], rt[0], rb[0], 0])
        tfm_b = max([lt[1], lb[1], rt[1], rb[1], 0])

        tfm_l = max(tfm_l, 0)
        tfm_t = max(tfm_t, 0)
        if not invert:
            tfm_l = min(tfm_l, self.dst_w)
            tfm_t = min(tfm_t, self.dst_h)
            tfm_r = min(tfm_r, self.dst_w)
            tfm_b = min(tfm_b, self.dst_h)

        return [tfm_l, tfm_t, tfm_r, tfm_b]
