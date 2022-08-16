'''
Copyright (C) 2022 JABIL

'''
from enum import Enum


__all__ = ['ClassificationLabelInfo', 'ClassificationLabelInfoList',
           'ObjDetectionLabelInfo', 'ObjDetectionLabelInfoList',
           'ObjDetectionOrientedLabelInfo', 'ObjDetectionOrientedLabelInfoList',
           'InstanceSegmLabelInfo', 'InstanceSegmLabelInfoList',
           'SemanticSegmLabelInfo', 'SemanticSegmLabelInfoList']


class BaseLabelInfo(dict):
    def __init__(self, info=None):
        if info is not None:
            super().__init__(info)

        self.split_type = 'train'
        self.image_size = (0, 0)

    def labels(self):
        raise NotImplementedError


class ClassificationLabelInfo(BaseLabelInfo):
    def __init__(self, info=None):
        super().__init__(info)
        if 'label' not in self:
            self['label'] = None

    def labels(self):
        return [self['label']]


class ObjDetectionLabelInfo(BaseLabelInfo):
    '''
        labels: ['A', 'B', 'A', ...]
        boxes: [[l,t,r,b], [l,t,r,b], ...]
    '''
    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self.labels = []
        if 'boxes' not in self:
            self.boxes = []

    def labels(self):
        return self['labels']

    def boxes(self):
        return self['boxes']

    def nms(self, iou_threshold=0.5):
        raise NotImplementedError

    def tfm(self, func):
        raise NotImplementedError

    def filter(self, func):
        raise NotImplementedError

    def crop(self, box_size):
        raise NotImplementedError

    def offset(self, xy):
        raise NotImplementedError

    def scale(self, ratio):
        raise NotImplementedError


class ObjDetectionOrientedLabelInfo(BaseLabelInfo):
    '''
        labels: ['A', 'B', 'A', ...]
        rot_boxes: [[x,y,w,h,r], [x,y,w,h,r], ...]
    '''
    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self.labels = []
        if 'rot_boxes' not in self:
            self.rot_boxes = []

    def labels(self):
        return self['labels']

    def nms(self, iou_threshold=0.5):
        raise NotImplementedError

    def boxes(self):
        raise NotImplementedError

    def rot_boxes(self):
        return self['rot_boxes']

    def tfm(self, func):
        raise NotImplementedError

    def filter(self, func):
        raise NotImplementedError

    def crop(self, box_size):
        raise NotImplementedError

    def offset(self, xy):
        raise NotImplementedError

    def scale(self, ratio):
        raise NotImplementedError


class InstanceSegmLabelInfo(BaseLabelInfo):
    '''
        labels: ['A', 'B', 'A', ...]
        polygons: [[[x1,y1],[x2,y2], ...], ...[[x1,y1], [x2,y2], ...]]
    '''
    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self.labels = []
        if 'polygons' not in self:
            self.polygons = []

    def labels(self):
        return self['labels']

    def boxes(self):
        raise NotImplementedError

    def rot_boxes(self):
        raise NotImplementedError

    def polygons(self):
        return self['polygons']

    def nms(self, iou_threshold=0.5):
        raise NotImplementedError

    def tfm(self, func):
        raise NotImplementedError

    def filter(self, func):
        raise NotImplementedError

    def crop(self, box_size):
        raise NotImplementedError

    def offset(self, xy):
        raise NotImplementedError

    def scale(self, ratio):
        raise NotImplementedError


class SemanticSegmLabelInfo(BaseLabelInfo):
    '''
        labels: ['A', 'B', ...]
        regions: [[[y,xs,xe], ...], ...]
    '''
    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self.labels = []
        if 'regions' not in self:
            self.regions = None

    def labels(self):
        return self['labels']

    def mask(self):
        raise NotImplementedError

    def tfm(self, func):
        raise NotImplementedError

    def filter(self, func):
        raise NotImplementedError

    def crop(self, box_size):
        raise NotImplementedError

    def offset(self, xy):
        raise NotImplementedError

    def scale(self, ratio):
        raise NotImplementedError


class BaseLabelInfoList(list):
    def labels(self):
        return [l for info in self for l in self.labels()]

    def labelset(self):
        return sorted(list(set(self.labels())))

    def show_dist(self):
        raise NotImplementedError


class ClassificationLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([ClassificationLabelInfo(info) for info in info_list])

    def show_dist(self):
        raise NotImplementedError


class ObjDetectionLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([ObjDetectionLabelInfo(info) for info in info_list])

    def nms(self, iou_threshold=0.5):
        raise ObjDetectionLabelInfoList([info.nms(iou_threshold) for info in self])

    def tfm(self, func):
        raise ObjDetectionLabelInfoList([info.tfm(func) for info in self])

    def filter(self, func):
        raise ObjDetectionLabelInfoList([info.filter(func) for info in self])

    def crop(self, box_size):
        raise ObjDetectionLabelInfoList([info.crop(box_size) for info in self])

    def offset(self, xy):
        raise ObjDetectionLabelInfoList([info.offset(xy) for info in self])

    def scale(self, ratio):
        raise ObjDetectionLabelInfoList([info.scale(ratio) for info in self])

    def show_dist(self):
        raise NotImplementedError


class ObjDetectionOrientedLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([ObjDetectionOrientedLabelInfo(info) for info in info_list])

    def nms(self, iou_threshold=0.5):
        raise ObjDetectionOrientedLabelInfoList([info.nms(iou_threshold) for info in self])

    def tfm(self, func):
        raise ObjDetectionOrientedLabelInfoList([info.tfm(func) for info in self])

    def filter(self, func):
        raise ObjDetectionOrientedLabelInfoList([info.filter(func) for info in self])

    def crop(self, box_size):
        raise ObjDetectionOrientedLabelInfoList([info.crop(box_size) for info in self])

    def offset(self, xy):
        raise ObjDetectionOrientedLabelInfoList([info.offset(xy) for info in self])

    def scale(self, ratio):
        raise ObjDetectionOrientedLabelInfoList([info.scale(ratio) for info in self])

    def show_dist(self):
        raise NotImplementedError


class InstanceSegmLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([InstanceSegmLabelInfo(info) for info in info_list])

    def nms(self, iou_threshold=0.5):
        raise InstanceSegmLabelInfoList([info.nms(iou_threshold) for info in self])

    def tfm(self, func):
        raise InstanceSegmLabelInfoList([info.tfm(func) for info in self])

    def filter(self, func):
        raise InstanceSegmLabelInfoList([info.filter(func) for info in self])

    def crop(self, box_size):
        raise InstanceSegmLabelInfoList([info.crop(box_size) for info in self])

    def offset(self, xy):
        raise InstanceSegmLabelInfoList([info.offset(xy) for info in self])

    def scale(self, ratio):
        raise InstanceSegmLabelInfoList([info.scale(ratio) for info in self])

    def show_dist(self):
        raise NotImplementedError


class SemanticSegmLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([SemanticSegmLabelInfo(info) for info in info_list])

    def nms(self, iou_threshold=0.5):
        raise SemanticSegmLabelInfoList([info.nms(iou_threshold) for info in self])

    def tfm(self, func):
        raise SemanticSegmLabelInfoList([info.tfm(func) for info in self])

    def filter(self, func):
        raise SemanticSegmLabelInfoList([info.filter(func) for info in self])

    def crop(self, box_size):
        raise SemanticSegmLabelInfoList([info.crop(box_size) for info in self])

    def offset(self, xy):
        raise SemanticSegmLabelInfoList([info.offset(xy) for info in self])

    def scale(self, ratio):
        raise SemanticSegmLabelInfoList([info.scale(ratio) for info in self])

    def show_dist(self):
        raise NotImplementedError
