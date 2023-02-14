from pyjvl import *
from pyjvl.run_time.tensorrt_infer.model.inference_base import TrtBaseInference

class YoloXTrt(TrtBaseInference):
    def predict(self, out, input_sizes, img_sizes, labelset, box_tfm, box_score_thresh, box_nms_thresh):
        if box_nms_thresh != None:
            res = YOLOX.post_process(out, input_sizes, img_sizes, labelset, box_tfm=box_tfm,
                                 box_score_thresh=box_score_thresh, box_nms_thresh=box_nms_thresh)
        else:
            res = YOLOX.post_process(out, input_sizes, img_sizes, labelset, box_tfm=box_tfm,
                                     box_score_thresh=box_score_thresh)
        return res
