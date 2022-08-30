'''
Copyright (C) 2022 JABIL

'''
import torch
from enum import Enum
from copy import deepcopy
import random
import numpy as np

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

    def to_tensor(self, img_w, img_h):
        raise NotImplementedError


class ClassificationLabelInfo(BaseLabelInfo):
    """
    labels: ['A']
    """
    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self['labels'] = []

    def to_tensor(self, img_w, img_h):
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

    def to_tensor(self, img_w, img_h):
        info_t = deepcopy(self)
        if len(info_t['labels']) > 0:
            info_t['boxes'] = torch.as_tensor(info_t['boxes'], dtype=torch.float32)
        else:
            info_t['boxes'] = torch.zeros((0, 4), dtype=torch.float32)
        return info_t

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

    def to_tensor(self, img_w, img_h):
        info_t = deepcopy(self)
        if len(info_t['labels']) > 0:
            info_t['rot_boxes'] = torch.as_tensor(info_t['rot_boxes'], dtype=torch.float32)
        else:
            info_t['rot_boxes'] = torch.zeros((0, 5), dtype=torch.float32)
        return info_t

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

    def to_tensor(self, img_w, img_h):
        info_t = deepcopy(self)
        return info_t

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
        regions: [[[xs,xe,y], ...], ...]
    '''

    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self.labels = []
        if 'regions' not in self:
            self.regions = None

    def mask(self):
        raise NotImplementedError

    def to_tensor(self, img_w, img_h):
        info_t = deepcopy(self)
        return info_t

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

    def random_split(self, train_pct=0.6, val_pct=0.2):
        '''
        randomly traverse the current infos,
        select the best allocation method for each sample according to the ratio with the target target
        test_pct is decided by train_pct and val_pct
        the sum of train_pct and val_pct Should be less than or equal to 1

        train_pct (float or np.array([class1, class2, ...]))
        val_pct (float or np.array([class1, class2, ...]))
        '''

        def get_distance(cur_dist, target_dist):
            # get distribution distance difference
            return np.sum(np.square(cur_dist - target_dist))

        def move_cal(sample_array, next_state, cur_dist, target_dist):
            # get new distribution and distance of next_state
            next_dist = cur_dist.copy()
            next_dist[:, next_state] += sample_array
            next_distance = get_distance(next_dist, target_dist)
            return next_dist, next_distance

        class_dist = self.get_dist()
        class_name_array = list(class_dist.keys())
        class_num = len(class_dist)
        split_dict = {0: 'train', 1: 'val', 2: 'test'}
        sample_num = len(self)

        # mat is categories and samples array
        mat = np.zeros((class_num, sample_num))
        for index, info in enumerate(self):
            for label in info['labels']:
                mat[class_name_array.index(label)][index] += 1
            if len(info['labels']) == 0:
                mat[class_name_array.index('backgroud')][index] += 1
        mat = mat / np.sum(mat, axis=1, keepdims=True)

        # target_dist and cur_dist is categories and split array
        split_array = [-1] * sample_num
        target_dist = np.zeros((len(class_dist), 3))
        cur_dist = np.zeros((len(class_dist), 3))
        test_pct = 1 - train_pct - val_pct
        target_dist[:, 0] = train_pct
        target_dist[:, 1] = val_pct
        target_dist[:, 2] = test_pct

        # traverse the sample and select the distribution according to the distance
        idx = list(range(len(self)))
        random.shuffle(idx)
        for index in idx:
            sample_array = mat[:, index]
            distance_array = []
            dist_array = []
            for next_state in range(3):
                next_dist, next_distance = move_cal(sample_array, next_state, cur_dist, target_dist)
                distance_array.append(next_distance)
                dist_array.append(next_dist)
            min_index = np.argmin(np.array(distance_array)).item()
            cur_dist = dist_array[min_index]
            split_array[index] = min_index

        # override split
        for index, item in enumerate(split_array):
            self[index].split_type = split_dict[item]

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
