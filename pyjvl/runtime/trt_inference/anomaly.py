from pyjvl import *
from pyjvl.runtime.trt_inference.inference_base import TrtBaseInference

class AnormalTrt(TrtBaseInference):
    def predict(self, out, socre_thres, input_size, img_size, border_ratio):

        res = UFAD.box_post_process(out, score_thresh=socre_thres,
                                        input_size=input_size, image_sizes=[img_size], border_ratio=border_ratio)

        return res
