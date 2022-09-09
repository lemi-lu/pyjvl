'''
Copyright (C) 2022 JABIL

'''
import random
from copy import deepcopy

import numpy as np
import torch

from ..utilities import *

__all__ = ['ClassificationLabelInfo', 'ClassificationLabelInfoList',
           'ObjDetectionLabelInfo', 'ObjDetectionLabelInfoList',
           'ObjDetectionOrientedLabelInfo', 'ObjDetectionOrientedLabelInfoList',
           'InstanceSegmLabelInfo', 'InstanceSegmLabelInfoList',
           'SemanticSegmLabelInfo', 'SemanticSegmLabelInfoList', 'BaseLabelInfo', 'BaseLabelInfoList']


class BaseLabelInfo(dict):
    ''' Base Label info for single image

    info.split_type is one of ['train', 'val', 'test']
    info.image_size is (H, W) or (H, W, C)
    '''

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

    @classmethod
    def from_sample(cls, sample, dataset_info=None):
        '''
        read info from fiftyone sample
        '''
        info = cls()
        info.image_size = get_img_shape(sample.filepath)
        for tag in sample.tags:
            if tag in ['train', 'val', 'test']:
                info.split_type = tag
                break
        return info

    def to_sample(self, img_path, dataset_info=None, predict_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        sample = fo.Sample(img_path)
        sample['tags'].append(self.split_type)
        self.image_size = get_img_shape(img_path)
        return sample


class ClassificationLabelInfo(BaseLabelInfo):
    '''
    Classification Label info for single image

    info['labels']: ['apple']         for single label classification
    info['labels']: ['apple', 'pear'] for multi label classification

    info['scores']: [0.8]         predict scores

    info.split_type is one of ['train', 'val', 'test']
    info.image_size is (H, W) or (H, W, C)
    '''

    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self['labels'] = []

    def to_tensor(self, img_w, img_h):
        info_t = deepcopy(self)
        return info_t

    @classmethod
    def from_sample(cls, sample, dataset_info=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, dataset_info)
        labels = []
        if sample.ground_truth.__class__.__name__ == 'Classification':
            labels.append(sample.ground_truth.label)
        else:
            for i in sample.ground_truth.classifications:
                labels.append(i.label)
        info['labels'] = labels
        return cls(info)

    def to_sample(self, img_path, dataset_info=None, predict_info=None):
        '''
        get fiftyone sample from info and img_path
        predict_info should contain all label
        '''
        import fiftyone as fo
        sample = super().to_sample(img_path, dataset_info)
        labelset = dataset_info.labelset
        multi_label = dataset_info.multi_label
        if not multi_label:
            sample['ground_truth'] = fo.Classification(label=self['labels'][0], confidence=1)
        else:
            sample['ground_truth'] = fo.Classifications(
                classifications=[fo.Classification(label=label, confidence=1) for label in self['labels']])
        if predict_info is None:
            return sample
        scores = [0] * len(labelset)
        for label, score in zip(predict_info['labels'], predict_info['scores']):
            if label is not None:
                scores[labelset.index(label)] = score
            else:
                scores = None
        if not multi_label and scores is not None:
            target = np.argmax(np.array(scores))
            sample['predictions'] = fo.Classification(label=labelset[target], confidence=scores[target],
                                                      logits=np.log(np.array(scores) + 1e-8))
        if multi_label and scores is not None:
            sample['predictions'] = fo.Classifications(classifications=[fo.Classification(
                label=labelset[target],
                confidence=scores[target],
            ) for target in range(len(labelset))], logits=np.log(np.array(scores) + 1e-8))
        return sample


class ObjDetectionLabelInfo(BaseLabelInfo):
    '''
    ObjDetection Label info for single image

    info['labels']: ['apple',   'pear',    ...]
    info['boxes']:  [[l,t,r,b], [l,t,r,b], ...]
                    l,t,r,b: is pixel coordinates of left/top/right/bottom

    info['scores'] = [0.8, 0.7, ...]         predict scores

    info.split_type is one of ['train', 'val', 'test']
    info.image_size is (H, W) or (H, W, C)
    '''

    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self['labels'] = []
        if 'boxes' not in self:
            self['boxes'] = []

    def boxes(self):
        return self['boxes']

    def to_tensor(self, img_w, img_h):
        info_t = deepcopy(self)
        if len(info_t['labels']) > 0:
            info_t['boxes'] = torch.as_tensor(info_t['boxes'], dtype=torch.float32)
        else:
            info_t['boxes'] = torch.zeros((0, 4), dtype=torch.float32)
        return info_t

    @classmethod
    def from_sample(cls, sample, dataset_info=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, dataset_info)
        labels = []
        boxes = []
        for detection in sample.ground_truth.detections:
            label = detection.label
            box = detection.bounding_box
            box = scale_to_real(box, info.image_size)
            box = ltwh_to_ltrb(box)
            labels.append(label)
            boxes.append(box)
        info['labels'] = labels
        info['boxes'] = boxes
        return cls(info)

    def to_sample(self, img_path, dataset_info=None, predict_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        sample = super().to_sample(img_path, dataset_info)
        sample['ground_truth'] = fo.Detections(
            detections=[fo.Detection(label=label, bounding_box=real_to_scale(ltrb_to_ltwh(box),
                                                                             img_shape=self.image_size)) for label, box
                        in zip(self['labels'], self['boxes'])])

        if predict_info is None:
            return sample
        detections = []
        for label, score, box in zip(predict_info['labels'], predict_info['scores'], predict_info['boxes']):
            if label is None:
                break
            box = real_to_scale(ltrb_to_ltwh(box), self.image_size)
            detections.append(
                fo.Detection(
                    label=label,
                    bounding_box=box,
                    confidence=score
                )
            )
        sample["predictions"] = fo.Detections(detections=detections)
        return sample

    def do_imgaug_tfm(self, tfm, img_shape):
        '''
        tfm: imgaug.augmenters
        img_shape: (H, W, C)
        '''
        import imgaug
        info = deepcopy(self)
        xyxy_arr = np.array([box for box in info['boxes']], dtype=np.float32)
        bbs = imgaug.BoundingBoxesOnImage.from_xyxy_array(xyxy_arr, shape=img_shape)
        bbs = tfm.augment_bounding_boxes([bbs])[0]
        bbs_keep = bbs.remove_out_of_image_fraction(0.5)
        valid_mask = [i for i, box in enumerate(bbs.bounding_boxes) if box in bbs_keep.bounding_boxes]
        bbs_keep = bbs_keep.clip_out_of_image()
        xyxy_arr = bbs_keep.to_xyxy_array(dtype=np.float32)
        info['boxes'] = xyxy_arr.tolist()
        for k, v in info.items():
            if k != 'boxes':
                info[k] = [v[i] for i in valid_mask]
        return info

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
    ObjDetectionOriented Label info for single image

    info['labels']:    ['apple',     'pear',      ...]
    info['rot_boxes']: [[x,y,w,h,r], [x,y,w,h,r], ...]
                    x,y,w,h: is pixel coordinates of center-x, center-y, width, height
                    r: is degree

                 (90 deg)
          (135 deg) | (45 deg)
                \   |  /
                 \  | /
        (180 deg)---|----> x (0 deg)
                  / | \\
                 /  |  \\
          (-135 deg)|  (-45 deg)
                (-90 deg)

    info['scores'] = [0.8, 0.7, ...]         predict scores

    info.split_type is one of ['train', 'val', 'test']
    info.image_size is (H, W) or (H, W, C)
    '''

    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self['labels'] = []
        if 'rot_boxes' not in self:
            self['rot_boxes'] = []

    @classmethod
    def from_sample(cls, sample, dataset_info=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, dataset_info)
        labels = []
        rot_boxes = []
        for Polyline in sample.ground_truth.polylines:
            label = Polyline.label
            polygon = Polyline.points
            polygon = scale_to_real(polygon, info.image_size)
            rot_box = polygon_to_rot_box(polygon)
            labels.append(label)
            rot_boxes.append(rot_box)
        info['labels'] = labels
        info['rot_boxes'] = rot_boxes
        return cls(info)

    def to_sample(self, img_path, dataset_info=None, predict_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        sample = super().to_sample(img_path, dataset_info)
        sample['ground_truth'] = fo.Polylines(polylines=[
            fo.Polyline(label=label, closed=True, filled=True,
                        points=[real_to_scale(rot_box_to_polygon(rot_box), img_shape=self.image_size)]) for
            label, rot_box in zip(self['labels'], self['rot_boxes'])])
        if predict_info is None:
            return sample
        polygons = []
        for label, score, rot_box in zip(predict_info['labels'], predict_info['scores'], predict_info['rot_boxes']):
            if label is None:
                break
            polygon = [real_to_scale(rot_box_to_polygon(rot_box), img_shape=self.image_size)]
            polygons.append(
                fo.Polyline(
                    label=label,
                    closed=True,
                    points=polygon,
                    confidence=score, filled=True,
                )
            )
        sample["predictions"] = fo.Polylines(polylines=polygons)
        return sample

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
    InstanceSegm Label info for single image

    info['labels']:    ['apple',                'pear',                  ...]
    info['polygons']:  [[(x1,y1),(x2,y2), ...], [(x1,y1), (x2,y2), ...], ...]
                    x,y: is pixel coordinates

    info['scores'] = [0.8, 0.7, ...]         predict scores

    info.split_type is one of ['train', 'val', 'test']
    info.image_size is (H, W) or (H, W, C)
    '''

    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self['labels'] = []
        if 'polygons' not in self:
            self['polygons'] = []

    @classmethod
    def from_sample(cls, sample, dataset_info=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, dataset_info)
        labels = []
        polygons = []
        for Polyline in sample.ground_truth.polylines:
            label = Polyline.label
            polygon = Polyline.points[0]
            polygon = scale_to_real(polygon, info.image_size)
            labels.append(label)
            polygons.append(polygon)
        info['labels'] = labels
        info['polygons'] = polygons
        return cls(info)

    def to_sample(self, img_path, dataset_info=None, predict_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        sample = super().to_sample(img_path, dataset_info)
        sample['ground_truth'] = fo.Polylines(
            polylines=[fo.Polyline(label=label, closed=True, filled=True,
                                   points=[real_to_scale(polygon, img_shape=self.image_size)]) for
                       label, polygon in zip(self['labels'], self['polygons'])])
        if predict_info is None:
            return sample
        polygons = []
        for label, score, polygon in zip(predict_info['labels'], predict_info['scores'], predict_info['polygons']):
            if label is None:
                break
            polygon = [real_to_scale(polygon, self.image_size)]
            polygons.append(
                fo.Polyline(
                    label=label,
                    closed=True,
                    points=polygon,
                    confidence=score,
                    filled=True,
                )
            )
        sample["predictions"] = fo.Polylines(polylines=polygons)
        return sample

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
    SemanticSegm Label info for single image

    info['labels']:  ['apple',          'pear',           ...]
    info['regions']: [[[xs,xe,y], ...], [[xs,xe,y], ...], ...]
                    xs,xe,y: is pixel coordinates of x-start/x-end/y
            eg:

                  (Width=6)
                   012345      region is: xs, xe, y
                   ------               [ |   |   |
                 0|   ** | ------------> [3,  4,  0],
      (Height=4) 1| ***  | ------------> [1,  3,  1],
                 2|***   | ------------> [0,  2,  2]
                 3|      |
                   ------               ]

    info['scores'] = [0.8, 0.7, ...]         predict scores

    info.split_type is one of ['train', 'val', 'test']
    info.image_size is (H, W) or (H, W, C)
    '''

    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self['labels'] = []
        if 'regions' not in self:
            self['regions'] = []

    @classmethod
    def from_sample(cls, sample, dataset_info=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, dataset_info)
        mask = sample.ground_truth.mask
        info = cls(info)
        labels, regions = info.from_mask(mask, dataset_info.labelset)
        info['labels'] = labels
        info['regions'] = regions
        return info

    def to_sample(self, img_path, dataset_info=None, predict_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        assert dataset_info is not None
        sample = super().to_sample(img_path, dataset_info)
        mask = self.to_mask(dataset_info.labelset)
        label = fo.Segmentation(mask=mask)
        sample['labels'] = self['labels']
        sample['ground_truth'] = label
        if predict_info is None:
            return sample
        mask = predict_info.to_mask(dataset_info.labelset)
        sample["predictions"] = fo.Segmentation(mask=mask)
        return sample

    def to_mask(self, labelset, mask_size=None):
        '''
        get mask from info and dataset_info

        mask (np.ndarray, np.uint16): (H, W)
        mask_size (H, W)
        '''
        if mask_size is None:
            mask_size = (self.image_size[0], self.image_size[1])
        mask = np.zeros(mask_size, dtype=np.uint16)
        for label, region in zip(self['labels'], self['regions']):
            temp_mask = rle_to_mask(region, mask_size)
            reverse_mask_targets = dict(zip(labelset, list(range(len(labelset)))))
            index = reverse_mask_targets[label]
            mask[temp_mask != 0] = index
        return mask

    def from_mask(self, mask, labelset):
        '''
        mask (np.ndarray, np.uint16): (H, W)
        get info from mask and dataset_info
        '''
        labels = []
        regions = []
        info = deepcopy(self)
        for i in range(1, len(labelset)):
            if i in mask:
                label = labelset[i]
                temp_mask = mask.copy()
                temp_mask[temp_mask != i] = 0
                region = mask_to_rle(temp_mask)
                labels.append(label)
                regions.append(region)
        info['labels'] = labels
        info['regions'] = regions
        return info

    def to_tensor(self, img_w, img_h):
        info_t = deepcopy(self)
        return info_t

    def do_imgaug_tfm(self, tfm, img_shape, labelset):
        '''
        tfm: imgaug.augmenters
        img_shape: (H, W, C)
        '''
        from imgaug.augmentables.segmaps import SegmentationMapsOnImage
        img_h, img_w = img_shape[:2]
        mask = self.to_mask(labelset, (img_h, img_w))
        segmap = SegmentationMapsOnImage(mask, shape=mask.shape)
        segmap_aug = tfm(segmentation_maps=segmap)
        mask = segmap_aug.get_arr()
        info = self.from_mask(mask, labelset)
        return info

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
                labels += ['background']
        return labels

    def labelset(self):
        label_set = sorted(list(set(self.labels())))
        if 'background' in label_set:
            label_set.remove('background')
        label_set.insert(0, 'background')
        return label_set

    def is_multi_label(self):
        return True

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
                mat[class_name_array.index('background')][index] += 1
        mat = mat / (np.sum(mat, axis=1, keepdims=True) + 1e-16)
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
        import plotly
        import plotly.express as px
        label_names = []
        split_types = []
        image_sizes = []
        for info in self:
            labels = info['labels']
            if not labels:
                labels = ['background']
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
        keys = ['Label Count', 'Image Size', 'Split Type', 'Label Name']
        sort_list = [list(t) for t in zip(*sorted(zip(*[data[key] for key in keys]), reverse=True))]
        for key, item in zip(keys, sort_list):
            data[key] = item
        if int(plotly.__version__.split('.')[0]) >= 5:
            fig = px.bar(data, x='Label Name', y='Label Count', color='Split Type', pattern_shape='Image Size')
        else:
            fig = px.bar(data, x='Label Name', y='Label Count', color='Split Type')
        fig.show()


class ClassificationLabelInfoList(BaseLabelInfoList):
    ''' Classification infos for ClassificationDataset
    '''

    def __init__(self, info_list):
        super().__init__([ClassificationLabelInfo(info) for info in info_list])

    def labelset(self):
        label_set = sorted(list(set(self.labels())))
        if 'background' in label_set:
            label_set.remove('background')
            label_set.insert(0, 'background')
        return label_set

    def is_multi_label(self):
        for info in self:
            if len(info['labels']) > 1:
                return True
        return False


class ObjDetectionLabelInfoList(BaseLabelInfoList):
    ''' ObjDetection infos for ObjDetectionDataset
    '''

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
    ''' ObjDetectionOriented infos for ObjDetectionOrientedDataset
    '''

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
    ''' InstanceSegm infos for InstanceSegmDataset
    '''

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
    ''' SemanticSegm infos for SemanticSegmDataset
    '''

    def __init__(self, info_list):
        super().__init__([SemanticSegmLabelInfo(info) for info in info_list])

    def labels(self):
        labels = ['background']
        for info in self:
            if info['labels']:
                labels += info['labels']
        return labels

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
