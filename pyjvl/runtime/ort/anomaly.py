'''
Copyright (C) 2022 JABIL

'''
from pyjvl import *
from pyjvl.runtime.ort.inference_base import OrtBase


class AnomalyOrt(OrtBase):
    def predict(self, img, socre_thres, input_size, img_size, border_ratio):
        out = self.forward(img)
        res = UFAD.box_post_process(out.numpy(), score_thresh=socre_thres,
                                        input_size=input_size, image_sizes=[img_size], border_ratio=border_ratio)
        return res

AnormalyOrt = AnomalyOrt
