'''
Copyright (C) 2022 JABIL

'''
import cv2
import pytorch_lightning as pl

from pyjvl import DatasetInfo, ObjDetectionDataset
from pyjvl.obj_detection import YOLOX


def _resize(img, info):
    h, w = img.shape[:2]
    img = cv2.resize(img, (32, 32))
    h_s = 32. / h
    w_s = 32. / w
    boxes = info["boxes"]
    new_boxes = []
    for (l, t, r, b) in boxes:
        new_boxes.append([max(0, l * w_s), max(0, t * h_s), min(r * w_s, 32), min(b * h_s, 32)])
    info["boxes"] = new_boxes
    return img, info

def test_initialize():
    data_info = DatasetInfo(["a", "b", "c"])

    model = YOLOX(data_info)
    assert len(model.feature_names) == 3
    assert len(model.feature_strides) == 3
    print(model.feature_names)
    print(model.feature_strides)


def test_available_registry():
    assert len(YOLOX.available_backbones()) >= 1
    print(YOLOX.available_backbones())

