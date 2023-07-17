from pyjvl import *
from pyjvl.runtime.ort.inference_base import OrtBase


class DynamicUnetOrt(OrtBase):
    def predict(self, x, img_sizes, area_threshold=30, width_threshold=0, height_threshold=0, rle_tfm=None,
                seg_threshold=0, **kwargs):
        x = x.to(self.devices[0])
        outputs = self.forward(x)
        input_sizes = [x.shape[-2:]] * x.shape[0]
        data_info = self.get_data_info()
        labelset = data_info.labelset
        return DynamicUnet.post_process(outputs,
                                        input_sizes=input_sizes,
                                        img_sizes=img_sizes,
                                        classes=labelset,
                                        area_threshold=area_threshold,
                                        width_threshold=width_threshold,
                                        height_threshold=height_threshold,
                                        rle_tfm=rle_tfm,
                                        seg_threshold=seg_threshold,
                                        **kwargs)
