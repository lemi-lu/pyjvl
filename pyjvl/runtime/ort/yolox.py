'''
Copyright (C) 2022 JABIL

'''
from pyjvl import *
from pyjvl.runtime.ort import OrtBase


class YoloxOrt(OrtBase):
    def predict(self, img, input_sizes, img_sizes, box_tfm=None, box_score_thresh=0.05, box_nms_thresh=0.5, box_detections_per_img=100, **kwargs):
        out = self.forward(img)
        data_info = self.get_data_info()
        labelset = data_info.labelset
        if input_sizes is None:
            input_sizes = [img.shape[-2:]] * img.shape[0]
        res = YOLOX.post_process(out, input_sizes, img_sizes, labelset, box_tfm=box_tfm,
                                box_score_thresh=box_score_thresh, box_nms_thresh=box_nms_thresh,
                                box_detections_per_img=box_detections_per_img)
        return res

