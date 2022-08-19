'''
Copyright (C) 2022 JABIL

'''
from enum import Enum
from copy import deepcopy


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
        if hasattr(info, 'split_type'):
            self.split_type = info.split_type
        if hasattr(info, 'image_size'):
            self.image_size = info.image_size

    def to_tensor(self):
        raise NotImplementedError


class ClassificationLabelInfo(BaseLabelInfo):
    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self['labels'] = []

    def to_tensor(self):
        info_t = deepcopy(self)
        return info_t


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
        labels = []
        for info in self:
            if info['labels']:
                labels += info['labels']
            else:
                labels += ['backgroud']
        return labels

    def labelset(self):
        return sorted(list(set(self.labels())))

    def get_dist(self):
        '''
        Out:
            dist_info (dict):
                eg: {'cat': 200, 'dog': 300, 'pig': 500}
        '''
        labels = self.labels()
        labelset = self.labelset()
        dist_info = {label: labels.count(label) for label in labelset}
        return dist_info

    def show_dist(self):
        '''
        X is Label Name,
        Y is Label Count,
        Color is Split Type,
        pattern_shape is Image Size.
        '''
        import plotly.express as px
        label_names = []
        split_types = []
        image_sizes = []
        for info in self:
            labels = info['labels']
            if not labels:
                labels = ['backgroud']
            label_names += labels
            split_types += len(labels) * [info.split_type]
            image_sizes += len(labels) * [info.image_size]

        all_label_infos = list(zip(label_names, split_types, image_sizes))
        label_set = set(label_names)
        split_type_set = ('train', 'val', 'test')
        image_size_set = set(image_sizes)
        data = {
            'Label Name': [],
            'Label Count': [],
            'Split Type': [],
            'Image Size': []
        }
        for image_size in image_size_set:
            for split_type in split_type_set:
                for label in label_set:
                    count = all_label_infos.count((label, split_type, image_size))
                    data['Label Name'] += [label]
                    data['Split Type'] += [split_type]
                    data['Label Count'] += [count]
                    data['Image Size'] += [image_size]
        fig = px.bar(data, x='Label Name', y='Label Count', color='Split Type', pattern_shape='Image Size')
        fig.show()


class ClassificationLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([ClassificationLabelInfo(info) for info in info_list])


class ObjDetectionLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([ObjDetectionLabelInfo(info) for info in info_list])

    def nms(self, iou_threshold=0.5):
        return ObjDetectionLabelInfoList([info.nms(iou_threshold) for info in self])

    def tfm(self, func):
        return ObjDetectionLabelInfoList([info.tfm(func) for info in self])

    def filter(self, func):
        return ObjDetectionLabelInfoList([info.filter(func) for info in self])

    def crop(self, box_size):
        return ObjDetectionLabelInfoList([info.crop(box_size) for info in self])

    def offset(self, xy):
        return ObjDetectionLabelInfoList([info.offset(xy) for info in self])

    def scale(self, ratio):
        return ObjDetectionLabelInfoList([info.scale(ratio) for info in self])


class ObjDetectionOrientedLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([ObjDetectionOrientedLabelInfo(info) for info in info_list])

    def nms(self, iou_threshold=0.5):
        return ObjDetectionOrientedLabelInfoList([info.nms(iou_threshold) for info in self])

    def tfm(self, func):
        return ObjDetectionOrientedLabelInfoList([info.tfm(func) for info in self])

    def filter(self, func):
        return ObjDetectionOrientedLabelInfoList([info.filter(func) for info in self])

    def crop(self, box_size):
        return ObjDetectionOrientedLabelInfoList([info.crop(box_size) for info in self])

    def offset(self, xy):
        return ObjDetectionOrientedLabelInfoList([info.offset(xy) for info in self])

    def scale(self, ratio):
        return ObjDetectionOrientedLabelInfoList([info.scale(ratio) for info in self])


class InstanceSegmLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([InstanceSegmLabelInfo(info) for info in info_list])

    def nms(self, iou_threshold=0.5):
        return InstanceSegmLabelInfoList([info.nms(iou_threshold) for info in self])

    def tfm(self, func):
        return InstanceSegmLabelInfoList([info.tfm(func) for info in self])

    def filter(self, func):
        return InstanceSegmLabelInfoList([info.filter(func) for info in self])

    def crop(self, box_size):
        return InstanceSegmLabelInfoList([info.crop(box_size) for info in self])

    def offset(self, xy):
        return InstanceSegmLabelInfoList([info.offset(xy) for info in self])

    def scale(self, ratio):
        return InstanceSegmLabelInfoList([info.scale(ratio) for info in self])


class SemanticSegmLabelInfoList(BaseLabelInfoList):
    def __init__(self, info_list):
        super().__init__([SemanticSegmLabelInfo(info) for info in info_list])

    def nms(self, iou_threshold=0.5):
        return SemanticSegmLabelInfoList([info.nms(iou_threshold) for info in self])

    def tfm(self, func):
        return SemanticSegmLabelInfoList([info.tfm(func) for info in self])

    def filter(self, func):
        return SemanticSegmLabelInfoList([info.filter(func) for info in self])

    def crop(self, box_size):
        return SemanticSegmLabelInfoList([info.crop(box_size) for info in self])

    def offset(self, xy):
        return SemanticSegmLabelInfoList([info.offset(xy) for info in self])

    def scale(self, ratio):
        return SemanticSegmLabelInfoList([info.scale(ratio) for info in self])
