'''
Copyright (C) 2022 JABIL

'''
from pyjvl import *
from pyjvl.runtime.ort.inference_base import OrtBase
from torchvision import transforms


class EfficientADOrt(OrtBase):
    tfm_norm = transforms.Compose([
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])
    def predict(self, x, image_sizes=None, rle_tfm=None,
                score_thresh=None, area_thresh=0, to_objdet_info=False):
        '''
        x (torch.tensor (n, c, h, w)): input image

        img_sizes: List[Tuple(int, int, int)]: list of real image's size
        score_thresh (float): score threshold
        border_coef (float): Image boundary weakening factor, 1.618 means significant weakening,
                                 1.0 means no weakening
        border_ratio (0.05): border_size / image_size
        to_objdet_info (bool): output ObjDetectionLabelInfoList is out_objdet_info is true for speedup

        out:
            AnomalyLabelInfoList if to_objdet_info is False
            ObjDetectionLabelInfoList if to_objdet_info is True
        '''
        if score_thresh is None:
            score_thresh = (torch.sigmoid(self.best_threshold).item() - 0.5) * 2
        x = x.to('cuda')
        x = self.tfm_norm(x)
        input_size = x.shape[-2:]
        amap = self.forward(x)
        amap = amap[:, 0, :, :]
        if to_objdet_info:
            infos = EfficientAD.box_post_process(amap, score_thresh=score_thresh, area_thresh=area_thresh,
                                                 input_size=input_size, image_sizes=image_sizes, box_tfm=rle_tfm, )
        else:
            infos = EfficientAD.rle_post_process(amap, score_thresh=score_thresh, area_thresh=area_thresh,
                                                 input_size=input_size, image_sizes=image_sizes, rle_tfm=rle_tfm, )
        return infos

EFADOrt = EfficientADOrt


class UFADOrt(OrtBase):
    def predict(self, x, image_sizes=None, rle_tfm=None,
                score_thresh=0.05, area_thresh=0,
                border_coef=1.618, border_ratio=0.05, to_objdet_info=False):
        '''
        x (torch.tensor (n, c, h, w)): input image

        img_sizes: List[Tuple(int, int, int)]: list of real image's size
        score_thresh (float): score threshold
        border_coef (float): Image boundary weakening factor, 1.618 means significant weakening,
                                 1.0 means no weakening
        border_ratio (0.05): border_size / image_size
        to_objdet_info (bool): output ObjDetectionLabelInfoList is out_objdet_info is true for speedup

        out:
            AnomalyLabelInfoList if to_objdet_info is False
            ObjDetectionLabelInfoList if to_objdet_info is True
        '''
        input_size = x.shape[-2:]
        amap = self.forward(x)
        if to_objdet_info:
            infos = UFAD.box_post_process(amap, score_thresh=score_thresh, area_thresh=area_thresh,
                                          input_size=input_size, image_sizes=image_sizes, box_tfm=rle_tfm,
                                          border_coef=border_coef, border_ratio=border_ratio)
        else:
            infos = UFAD.rle_post_process(amap, score_thresh=score_thresh, area_thresh=area_thresh,
                                          input_size=input_size, image_sizes=image_sizes, rle_tfm=rle_tfm,
                                          border_coef=border_coef, border_ratio=border_ratio)
        return infos


class AnomalyOrt(OrtBase):
    '''
    will be 'deprecated'.
    '''
    def predict(self, img, socre_thres, input_size, img_size, border_ratio):
        out = self.forward(img)
        res = UFAD.box_post_process(out, score_thresh=socre_thres,
                                    input_size=input_size, image_sizes=[img_size], border_ratio=border_ratio)
        return res

AnormalyOrt = AnomalyOrt