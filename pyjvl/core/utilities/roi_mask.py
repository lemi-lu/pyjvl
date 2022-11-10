'''
Copyright (C) 2022 JABIL

'''
import numpy as np
import os
from .image import open_img, save_img
from pathlib import Path

__all__ = ['ROI', 'MASK']


class ROI(dict):
    def __init__(self, name_list, rot_box_list, template_img_path=None):
        super().__init__({name: rot_box for name, rot_box in zip (name_list, rot_box_list)})
        self.template_img_path = template_img_path

    def filter(self, name_list):
        '''
        name_list (list): roi_name not in this list will be remove
        '''
        from copy import deepcopy
        new = deepcopy(self)
        for name in self.keys():
            if name not in name_list:
                new.pop(name)
        return new

    def get(self, name, offset=None):
        from pyjvl._C import Point
        rot_box = self[name]
        if offset is not None:
            x_off, y_off, angle_off = offset
            x,y,w,h,r = rot_box
            pt = Point(x+x_off,y+y_off).rot(np.deg2rad(-angle_off), Point(0,0))
            rot_box = (pt.x, pt.y, w, h, r + angle_off)
        return rot_box

    @classmethod
    def from_dltp(cls, dltp_path):
        from pyjvl.core.integrations.mvtec_dlp.utils import SqliteDltpParsing
        db_data = SqliteDltpParsing(dltp_path).obj_from_dltp()
        assert db_data['project']['method'][0] == 'OBJECT_DETECTION_RECT2'
        imgs, infos = SqliteDltpParsing(dltp_path).to_dataset()
        assert len(infos) == 1
        return cls(infos[0]['labels'], infos[0]['rot_boxes'], imgs[0])

    def get_roi_img(self, img, roi_name, offset=None, mask=None):
        from pyjvl.core.utilities.perspective import Perspective
        rot_box = self.get(roi_name, offset)
        roi_img = Perspective(rot_box).tfm_img(img)
        if mask is not None:
            roi_mask = mask[roi_name]
            if len(roi_img.shape) == 3:
                roi_mask = roi_mask[:,:,None]
            roi_img = roi_img * roi_mask
        return roi_img

    def get_roi_imgs(self, img, offset=None, mask=None):
        imgs = dict()
        for roi_name in self.keys():
            imgs[roi_name] = self.get_roi_img(img, roi_name, offset, mask)
        return imgs

    def export_roi_imgs(self, out_dir):
        '''
        '''
        out_dir = Path(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        img = open_img(self.template_img_path)
        for roi_name in self.keys():
            roi_img = self.get_roi_img(img, roi_name)
            save_img(roi_img, out_dir / f'{roi_name}.png')


class MASK(dict):
    def __init__(self, name_list, mask_list):
        super().__init__({name: mask for name, mask in zip (name_list, mask_list)})

    @classmethod
    def from_dltp(cls, dltp_path):
        from pyjvl.core.data.dataset import SemanticSegmDataset
        data = SemanticSegmDataset.from_dltp(dltp_path)
        #data.infos = data.infos.crop()
        name_list = [img.stem for img in data.imgs]
        mask_list = [info.to_mask(data.labelset()) == 0 for info in data.infos]
        return cls(name_list, mask_list)
