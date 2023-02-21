'''
Copyright (C) 2023 JABIL

'''
from pyjvl import *
from pyjvl.runtime.trt_inference.inference_base import TrtBaseInference


class ClassifierTrt(TrtBaseInference):
    def predict(self, img):
        out = self.forward(img)
        data_info= self.get_data_info()
        labelset = data_info.labelset
        multi_label = data_info.multi_label
        res = Classifier.post_process(out, labelset, multi_label, topk=1)
        return res

