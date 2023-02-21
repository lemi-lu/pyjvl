'''
Copyright (C) 2023 JABIL

'''
from pyjvl import *
from pyjvl.runtime.trt_inference.inference_base import TrtBaseInference


class YoloXTrt(TrtBaseInference):
    def predict(self, img, input_sizes, img_sizes, box_tfm=None, box_score_thresh=None, box_nms_thresh=None):
        out = self.forward(img)
        data_info = self.get_data_info()
        labelset = data_info.labelset
        if box_nms_thresh != None:
            res = YOLOX.post_process(out, input_sizes, img_sizes, labelset, box_tfm=box_tfm,
                                 box_score_thresh=box_score_thresh, box_nms_thresh=box_nms_thresh)
        else:
            res = YOLOX.post_process(out, input_sizes, img_sizes, labelset, box_tfm=box_tfm,
                                     box_score_thresh=box_score_thresh)
        return res
