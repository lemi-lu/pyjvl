from pyjvl import *
from pyjvl.run_time.tensorrt_infer.model.inference_base import TrtBaseInference

class ClassifierTrt(TrtBaseInference):
    def predict(self, out, label_list):
        data_info = DatasetInfo(label_list, multi_label=False, img_channel=3)
        labelset = data_info.labelset
        multi_label = data_info.multi_label
        res = Classifier.post_process(out, labelset, multi_label, topk=1)
        return res
