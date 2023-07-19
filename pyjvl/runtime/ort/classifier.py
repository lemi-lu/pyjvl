'''
Copyright (C) 2022 JABIL

'''
from pyjvl import *
from pyjvl.runtime.ort.inference_base import OrtBase


class ClassifierOrt(OrtBase):
    def predict(self, img, topk=1, *args, **kwargs):
        out = self.forward(img)
        data_info = self.get_data_info()
        labelset = data_info.labelset
        multi_label = data_info.multi_label
        res = Classifier.post_process(out, labelset, multi_label, topk=topk)
        return res
