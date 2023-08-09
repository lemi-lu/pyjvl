'''
Copyright (C) 2022 JABIL

'''
import random
from copy import deepcopy
from pyjvl.core.utilities.perspective import Perspective
from ..utilities import *

__all__ = ['ClassificationLabelInfo', 'ClassificationLabelInfoList',
           'ObjDetectionLabelInfo', 'ObjDetectionLabelInfoList',
           'ObjDetectionOrientedLabelInfo', 'ObjDetectionOrientedLabelInfoList',
           'InstanceSegmLabelInfo', 'InstanceSegmLabelInfoList',
           'SemanticSegmLabelInfo', 'SemanticSegmLabelInfoList',
           'BaseLabelInfo', 'BaseLabelInfoList',
           'AnomalyLabelInfo', 'AnomalyLabelInfoList', 'tfm_pred_label']

PluralToSingularTable = {
    'labels': 'label',
    'scores': 'score',
    'boxes': 'box',
    'rot_boxes': 'rot_box',
    'polygons': 'polygon',
    'regions': 'region',
}


def tfm_pred_label(item):
    if item['score'] is not None:
        item['label'] += ":PRED"
    return item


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

        if 'labels' not in self:
            self['labels'] = []
        if 'scores' not in self:
            self['scores'] = [None] * len(self['labels'])

    def __add__(self, other):
        new = deepcopy(self)
        if len(other['labels']) == 0:
            return new
        for key, val in new.items():
            assert key in other
            val += other[key]
        return new

    def __getitem__(self, idx):
        if not isinstance(idx, int):
            return super().__getitem__(idx)

        assert idx < len(self['labels'])
        item = {}
        for key, val in self.items():
            item[PluralToSingularTable[key]] = val[idx]
        return item

    def __setitem__(self, idx, value):
        if not isinstance(idx, int):
            return super().__setitem__(idx, value)

        assert idx < len(self['labels'])
        for key, val in self.items():
            val[idx] = value[PluralToSingularTable[key]]

    def pop(self, idx):
        if not isinstance(idx, int):
            return super().pop(idx)

        item = {}
        for key, val in self.items():
            item[PluralToSingularTable[key]] = val.pop(idx)
        return item

    def append(self, item):
        for key, val in self.items():
            singular_key = PluralToSingularTable[key]
            if singular_key not in item.keys():
                val.append(None)
            else:
                val.append(item[singular_key])

    def clear(self):
        for key in self.keys():
            self[key] = []

    def filter(self, func):
        new = deepcopy(self)
        new.clear()
        for i in range(len(self['labels'])):
            item = self[i]
            if func(item):
                new.append(item)
        return new

    def tfm(self, func):
        new = deepcopy(self)
        for i in range(len(self['labels'])):
            new[i] = func(new[i])
        return new

    def do_imgaug_tfm(self, tfm, ori_img_shape, tfm_img_shape, labelset=None):
        return self

    def get_ground_truth_info(self):
        return self.filter(lambda item: item['score'] is None)

    def get_predict_info(self):
        return self.filter(lambda item: item['score'] is not None)

    def to_tensor(self, img_w, img_h):
        raise NotImplementedError

    @classmethod
    def from_sample(cls, sample, labelset=None):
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

    def to_sample(self, img_path, dataset_info=None, add_background=True):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        sample = fo.Sample(img_path)
        sample['tags'].append(self.split_type)
        ground_truth_info = self.get_ground_truth_info()
        predict_info = self.get_predict_info()
        if add_background:
            if len(predict_info['labels']) == 0:
                sample['is_pred_background'] = True
            else:
                sample['is_pred_background'] = False
            if len(ground_truth_info['labels']) == 0:
                sample['is_ground_truth_background'] = True
            else:
                sample['is_ground_truth_background'] = False
        return sample

    def get_propertys(self):
        return None

    def to_anomaly(self):
        raise NotImplementedError

    def sanity_check(self):
        assert self.split_type in ['train', 'val', 'test']
        assert type(self.image_size) == tuple
        assert 'labels' in self
        assert 'scores' in self
        assert isinstance(self['labels'], list)
        assert isinstance(self['scores'], list)
        number = len(self['labels'])
        for key, value in self.items():
            if key != 'labels' and len(value) != number:
                raise Exception("the number of labels and those of values not match!"
                                "\nplease check your label info carefully")

    def to_sub_info(self, rot_box_roi):
        raise NotImplementedError

    def to_master_info(self, rot_box_roi):
        raise NotImplementedError


class ClassificationLabelInfo(BaseLabelInfo):
    '''
    Classification Label info for single image

    info['labels']: ['apple']         for single label classification
    info['scores']: [None]

    info['labels']: ['apple', 'pear'] for single label classification with predict
    info['scores']: [None,    0.8]

    info['labels']: ['apple', 'pear'] for multi label classification
    info['scores']: [None,    None]

    info.split_type is one of ['train', 'val', 'test']
    info.image_size is (H, W) or (H, W, C)
    '''

    def __init__(self, info=None):
        super().__init__(info)

    def to_tensor(self, img_w, img_h):
        info_t = deepcopy(self)
        return info_t

    @classmethod
    def from_sample(cls, sample, labelset=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, labelset)
        if sample.ground_truth.__class__.__name__ == 'Classification':
            info.append({'label': sample.ground_truth.label})
        else:
            for i in sample.ground_truth.classifications:
                info.append({'label': i.label})
        return info

    def to_sample(self, img_path, dataset_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        sample = super().to_sample(img_path, dataset_info, add_background=False)
        ground_truth_info = self.get_ground_truth_info()
        predict_info = self.get_predict_info()
        labelset = dataset_info.labelset
        multi_label = dataset_info.multi_label
        if not multi_label:
            sample['ground_truth'] = fo.Classification(label=ground_truth_info['labels'][0], confidence=1)
        else:
            sample['ground_truth'] = fo.Classifications(
                classifications=[fo.Classification(label=label, confidence=1) for label in ground_truth_info['labels']])
        if len(predict_info['labels']) == 0:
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

    def to_anomaly(self):
        ''' convert to AnomalyLabelInfo
        '''
        labels = []
        for label in self['labels']:
            if label.lower() not in ['ok', 'good']:
                labels = ['bad']
                break

        regions = []
        if labels:
            h, w = self.image_size[:2]
            regions = [box_to_rle((0, 0, w - 1, h - 1))]
        info = AnomalyLabelInfo({'labels': labels, 'regions': regions})
        info.split_type = self.split_type
        info.image_size = self.image_size
        return info

    def to_sub_info(self, rot_box_roi):
        return self


class ObjDetectionLabelInfo(BaseLabelInfo):
    '''
    ObjDetection Label info for single image

    info['labels']: ['apple',   'pear',    ...]
    info['boxes']:  [[l,t,r,b], [l,t,r,b], ...]
                    l,t,r,b: is pixel coordinates of left/top/right/bottom

    info['scores'] = [None, None, 0.8, 0.7, ...]         predict scores
                        |
                        V
                    None is ground_truth

    info.split_type is one of ['train', 'val', 'test']
    info.image_size is (H, W) or (H, W, C)
    '''

    def __init__(self, info=None):
        super().__init__(info)
        if 'boxes' not in self:
            self['boxes'] = []
            assert len(self['labels']) == 0

    def boxes(self):
        return self['boxes']

    def to_tensor(self, img_w, img_h):
        import torch
        info_t = deepcopy(self)
        if len(info_t['labels']) > 0:
            info_t['boxes'] = torch.as_tensor(info_t['boxes'], dtype=torch.float32)
        else:
            info_t['boxes'] = torch.zeros((0, 4), dtype=torch.float32)
        return info_t

    @classmethod
    def from_sample(cls, sample, labelset=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, labelset)
        for detection in sample.ground_truth.detections:
            label = detection.label
            box = detection.bounding_box
            box = scale_to_real(box, info.image_size)
            box = ltwh_to_ltrb(box)
            info.append({'label': label, 'box': box})
        return info

    def to_sample(self, img_path, dataset_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        sample = super().to_sample(img_path, dataset_info)
        ground_truth_info = self.get_ground_truth_info()
        predict_info = self.get_predict_info()
        labelset = dataset_info.labelset
        sample['ground_truth'] = fo.Detections(detections=[fo.Detection(label=label, index=index,
                                                                        bounding_box=real_to_scale(ltrb_to_ltwh(box),
                                                                                                   img_shape=self.image_size))
                                                           for index, (label, box) in enumerate(
                zip(ground_truth_info['labels'], ground_truth_info['boxes']))])

        if len(predict_info['labels']) == 0:
            return sample
        detections = []
        for index, (label, score, box) in enumerate(
                zip(predict_info['labels'], predict_info['scores'], predict_info['boxes'])):
            if label is None:
                break
            box = real_to_scale(ltrb_to_ltwh(box), self.image_size)
            detections.append(
                fo.Detection(
                    label=label,
                    bounding_box=box,
                    confidence=score,
                    index=index,
                )
            )
        sample["predictions"] = fo.Detections(detections=detections)
        return sample

    def do_imgaug_tfm(self, tfm, ori_img_shape, tfm_img_shape, labelset=None):
        '''
        tfm: imgaug.augmenters
        ori_img_shape: (H, W, C)
        tfm_img_shape: (H, W, C)
        '''
        import imgaug
        info = deepcopy(self)
        xyxy_arr = np.array([box for box in info['boxes']], dtype=np.float32)
        bbs = imgaug.BoundingBoxesOnImage.from_xyxy_array(xyxy_arr, shape=ori_img_shape)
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

    def nms(self, iou_threshold=0.5, fields='all'):
        need_save = [True] * len(self['labels'])
        assert fields in ['all', 'predict', 'ground_truth']
        for index1, (label1, box1, score1) in enumerate(zip(self['labels'], self['boxes'], self['scores'])):
            for index2, (label2, box2, score2) in enumerate(zip(self['labels'], self['boxes'], self['scores'])):
                if index1 >= index2:
                    continue
                if fields == 'ground_truth' and (score1 is not None or score2 is not None):
                    continue
                if fields == 'predict' and (score1 is None or score2 is None):
                    continue
                if (score1 is None and score2 is not None) or (score1 is not None and score2 is None):
                    continue
                if label1 == label2:
                    iou = calc_box_iou(box1, box2)
                    if iou >= iou_threshold:
                        need_save[index2] = False
        new_info = deepcopy(self)
        new_info['labels'] = [label for label, save in zip(self['labels'], need_save) if save]
        new_info['boxes'] = [box for box, save in zip(self['boxes'], need_save) if save]
        new_info['scores'] = [score for score, save in zip(self['scores'], need_save) if save]
        return new_info

    def crop(self, box_size=None):
        def _clip(value, vmin, vmax):
            return min(max(value, vmin), vmax)

        def _clip_box(box, x_min, y_min, x_max, y_max):
            left = _clip(box[0], x_min, x_max)
            top = _clip(box[1], y_min, y_max)
            right = _clip(box[2], x_min, x_max)
            bottom = _clip(box[3], y_min, y_max)
            new_box = [left, top, right, bottom]
            if left == right or top == bottom:
                return None
            return new_box

        if box_size is None:
            box_size = [0, 0, self.image_size[1], self.image_size[0]]

        new_info = deepcopy(self)
        x_min, y_min, x_max, y_max = box_size
        new_boxes = []
        new_labels = []
        new_scores = []
        for label, score, box in zip(self['labels'], self['scores'], self['boxes']):
            new_box = _clip_box(box, x_min, y_min, x_max, y_max)
            if new_box is not None:
                new_boxes.append(new_box)
                new_labels.append(label)
                new_scores.append(score)
        new_info['boxes'] = new_boxes
        new_info['labels'] = new_labels
        new_info['scores'] = new_scores
        return new_info

    def offset(self, xy):
        new_info = deepcopy(self)
        x, y = xy
        new_info['boxes'] = [[box[0] + x, box[1] + y, box[2] + x, box[3] + y] for box in self['boxes']]
        return new_info

    def scale(self, ratio):
        new_info = deepcopy(self)
        if type(ratio) is float:
            w_ratio = ratio
            h_ratio = ratio
        else:
            w_ratio, h_ratio = ratio
        new_info['boxes'] = [[box[0] * w_ratio, box[1] * h_ratio, box[2] * w_ratio, box[3] * h_ratio] for box in
                             self['boxes']]
        return new_info

    def get_propertys(self):
        propertys_list = ['center_x', 'center_y', 'area', 'width', 'height', 'ratio']
        propertys_dict = {}
        for key in propertys_list:
            propertys_dict[key] = []
        for index, box in enumerate(self['boxes']):
            xywh_box = ltrb_to_xywh(box)
            propertys_dict['center_x'].append(xywh_box[0])
            propertys_dict['center_y'].append(xywh_box[1])
            propertys_dict['width'].append(xywh_box[2])
            propertys_dict['height'].append(xywh_box[3])
            propertys_dict['area'].append(xywh_box[2] * xywh_box[3])
            propertys_dict['ratio'].append(xywh_box[2] / xywh_box[3])
        return propertys_dict

    def to_anomaly(self):
        ''' convert to AnomalyLabelInfo
        '''
        labels = []
        regions = []
        for label, box in zip(self['labels'], self['boxes']):
            labels.append('bad')
            regions.append(box_to_rle(box, self.image_size))

        info = AnomalyLabelInfo({'labels': labels, 'regions': regions})
        info.split_type = self.split_type
        info.image_size = self.image_size
        return info

    def sanity_check(self):
        super().sanity_check()
        assert 'boxes' in self
        assert isinstance(self['boxes'], list)
        for box in self['boxes']:
            assert len(box) == 4
            assert isinstance(box, list)
            l, t, r, b = box

            if l < 0 or t < 0 or r < 0 or b < 0 or (r - l) <= 0 or (b - t) <= 0:
                raise Exception("the position of bounding box is incorrect!"
                                "\nplease check your box info carefully")

    def to_sub_info(self, rot_box_roi):
        new_info = self.__class__()
        p = Perspective(rot_box_roi)
        for i in range(len(self['labels'])):
            item = self[i]
            xywh = ltrb_to_xywh(item['box'])
            rot_box = xywh + [0]
            if calc_rot_box_iou(rot_box_roi, rot_box) > 0:
                item = deepcopy(item)
                item['box'] = p.tfm_box(item['box'])
                new_info.append(item)
        return new_info

    def to_master_info(self, rot_box_roi):
        new_info = deepcopy(self)
        p = Perspective(rot_box_roi)
        for i, box in enumerate(self['boxes']):
            box = p.tfm_box(box, invert=True)
            new_info['boxes'][i] = box
        return new_info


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

    info['scores'] = [None, 0.8, 0.7, ...]         predict scores
                        |
                        V
                    None is ground_truth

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
    def from_sample(cls, sample, labelset=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, labelset)
        for Polyline in sample.ground_truth.polylines:
            label = Polyline.label
            polygon = Polyline.points[0]
            polygon = [list(i) for i in polygon]
            polygon = scale_to_real(polygon, info.image_size)
            rot_box = polygon_to_rot_box(polygon)
            info.append({'label': label, 'rot_box': rot_box})
        return info

    def to_sample(self, img_path, dataset_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        sample = super().to_sample(img_path, dataset_info)
        ground_truth_info = self.get_ground_truth_info()
        predict_info = self.get_predict_info()
        labelset = dataset_info.labelset
        sample['ground_truth'] = fo.Polylines(polylines=[
            fo.Polyline(label=label, index=index, closed=True, filled=True,
                        angle=rot_box[-1],
                        points=[real_to_scale(rot_box_to_polygon(rot_box), img_shape=self.image_size)]) for
            index, (label, rot_box) in enumerate(zip(ground_truth_info['labels'], ground_truth_info['rot_boxes']))])
        if len(predict_info['labels']) == 0:
            return sample
        polygons = []
        for index, (label, score, rot_box) in enumerate(
                zip(predict_info['labels'], predict_info['scores'], predict_info['rot_boxes'])):
            if label is None:
                break
            polygon = [real_to_scale(rot_box_to_polygon(rot_box), img_shape=self.image_size)]
            polygons.append(
                fo.Polyline(
                    label=label,
                    index=index,
                    closed=True,
                    points=polygon,
                    angle=rot_box[-1],
                    confidence=score, filled=True,
                )
            )
        sample["predictions"] = fo.Polylines(polylines=polygons)
        return sample

    def nms(self, iou_threshold=0.5, fields='all'):
        need_save = [True] * len(self['labels'])
        assert fields in ['all', 'predict', 'ground_truth']
        for index1, (label1, rot_box1, score1) in enumerate(zip(self['labels'], self['rot_boxes'], self['scores'])):
            for index2, (label2, rot_box2, score2) in enumerate(zip(self['labels'], self['rot_boxes'], self['scores'])):
                if index1 >= index2:
                    continue
                if fields == 'ground_truth' and (score1 is not None or score2 is not None):
                    continue
                if fields == 'predict' and (score1 is None or score2 is None):
                    continue
                if (score1 is None and score2 is not None) or (score1 is not None and score2 is None):
                    continue
                if label1 == label2:
                    iou = calc_rot_box_iou(rot_box1, rot_box2)
                    if iou >= iou_threshold:
                        need_save[index2] = False
        new_info = deepcopy(self)
        new_info['labels'] = [label for label, save in zip(self['labels'], need_save) if save]
        new_info['rot_boxes'] = [rot_box for rot_box, save in zip(self['rot_boxes'], need_save) if save]
        new_info['scores'] = [score for score, save in zip(self['scores'], need_save) if save]
        return new_info

    def boxes(self):
        raise NotImplementedError

    def rot_boxes(self):
        return self['rot_boxes']

    def to_tensor(self, img_w, img_h):
        import torch
        info_t = deepcopy(self)
        if len(info_t['labels']) > 0:
            info_t['rot_boxes'] = torch.as_tensor(info_t['rot_boxes'], dtype=torch.float32)
        else:
            info_t['rot_boxes'] = torch.zeros((0, 5), dtype=torch.float32)
        return info_t

    def crop(self, box_size=None):
        raise NotImplementedError

    def offset(self, xy):
        new_info = deepcopy(self)
        x, y = xy
        new_info['rot_boxes'] = [[rot_box[0] + x, rot_box[1] + y,
                                  rot_box[2] + x, rot_box[3] + y, rot_box[4]] for rot_box in self['rot_boxes']]
        return new_info

    def scale(self, ratio):
        new_info = deepcopy(self)
        if type(ratio) is float:
            w_ratio = ratio
            h_ratio = ratio
        else:
            w_ratio, h_ratio = ratio
        new_info['rot_boxes'] = [[rot_box[0] * w_ratio, rot_box[1] * h_ratio, rot_box[2] * w_ratio,
                                  rot_box[3] * h_ratio, rot_box[4]] for rot_box in self['rot_boxes']]
        return new_info

    def get_propertys(self):
        propertys_list = ['center_x', 'center_y', 'area', 'width', 'height', 'ratio', 'degree']
        propertys_dict = {}
        for key in propertys_list:
            propertys_dict[key] = []
        for index, box in enumerate(self['rot_boxes']):
            propertys_dict['center_x'].append(box[0])
            propertys_dict['center_y'].append(box[1])
            propertys_dict['width'].append(box[2])
            propertys_dict['height'].append(box[3])
            propertys_dict['area'].append(box[2] * box[3])
            propertys_dict['ratio'].append(box[2] / box[3])
            propertys_dict['degree'].append(box[4])
        return propertys_dict

    def to_anomaly(self):
        ''' convert to AnomalyLabelInfo
        '''
        raise NotImplementedError

    def do_imgaug_tfm(self, tfm, ori_img_shape, tfm_img_shape, labelset=None):
        '''
        tfm: imgaug.augmenters
        ori_img_shape: (H, W, C)
        tfm_img_shape: (H, W, C)
        '''
        import imgaug
        from imgaug.augmentables import Keypoint, KeypointsOnImage
        info = deepcopy(self)
        kps = rot_boxes_to_kps(self['rot_boxes'])
        kps_on_img = KeypointsOnImage([Keypoint(x=kp[0], y=kp[1]) for kp in kps],
                                      shape=ori_img_shape)
        aug_kps_on_img = tfm.augment_keypoints([kps_on_img])[0]
        aug_kps = [(kp.x, kp.y) for kp in aug_kps_on_img.keypoints]
        info['rot_boxes'] = kps_to_rot_boxes(aug_kps, tfm_img_shape)
        info = info.filter(lambda item: item['rot_box'] is not None)
        return info

    def sanity_check(self):
        super().sanity_check()
        assert 'rot_boxes' in self
        assert isinstance(self['rot_boxes'], list)
        for rot_box in self['rot_boxes']:
            assert len(rot_box) == 5
            assert isinstance(rot_box, list)
            x, y, w, h, r = rot_box
            if x < 0 or y < 0 or w <= 0 or h <= 0 or r < -180 or r > 180:
                raise Exception("the position of rotate bounding box is incorrect!"
                                "\nplease check your rot_box info carefully")


class InstanceSegmLabelInfo(BaseLabelInfo):
    '''
    InstanceSegm Label info for single image

    info['labels']:    ['apple',                'pear',                  ...]
    info['polygons']:  [np.ndarray([(x1,y1),(x2,y2), ...]), np.ndarray([(x1,y1), (x2,y2), ...]), ...]
                    x,y: is pixel coordinates

    info['scores'] = [None, 0.8, 0.7, ...]         predict scores
                        |
                        V
                    None is ground_truth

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
    def from_sample(cls, sample, labelset=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, labelset)
        for Polyline in sample.ground_truth.polylines:
            label = Polyline.label
            polygon = [list(i) for i in Polyline.points[0]]
            polygon = scale_to_real(polygon, info.image_size)
            info.append({'label': label, 'polygon': np.array(polygon, dtype=np.float64)})
        return info

    def to_sample(self, img_path, dataset_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        sample = super().to_sample(img_path, dataset_info)
        ground_truth_info = self.get_ground_truth_info()
        predict_info = self.get_predict_info()
        labelset = dataset_info.labelset
        polygons = []
        for index, (label, polygon) in enumerate(zip(ground_truth_info['labels'], ground_truth_info['polygons'])):
            polygon = [tuple(i) for i in real_to_scale(polygon, img_shape=self.image_size)]
            polygons.append(fo.Polyline(label=label, closed=True, filled=True, points=[polygon]))
        sample['ground_truth'] = fo.Polylines(polylines=polygons)
        if len(predict_info['labels']) == 0:
            return sample

        polygons = []
        for index, (label, score, polygon) in enumerate(
                zip(predict_info['labels'], predict_info['scores'], predict_info['polygons'])):
            if label is None:
                break
            polygon = [tuple(i) for i in real_to_scale(polygon, self.image_size)]
            polygons.append(
                fo.Polyline(
                    label=label,
                    index=index,
                    closed=True,
                    points=[polygon],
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

    def nms(self, iou_threshold=0.5, fields='all'):
        need_save = [True] * len(self['labels'])
        assert fields in ['all', 'predict', 'ground_truth']
        for index1, (label1, polygon1, score1) in enumerate(zip(self['labels'], self['polygons'], self['scores'])):
            for index2, (label2, polygon2, score2) in enumerate(zip(self['labels'], self['polygons'], self['scores'])):
                if index1 >= index2:
                    continue
                if fields == 'ground_truth' and (score1 is not None or score2 is not None):
                    continue
                if fields == 'predict' and (score1 is None or score2 is None):
                    continue
                if (score1 is None and score2 is not None) or (score1 is not None and score2 is None):
                    continue
                if label1 == label2:
                    iou = calc_polygon_iou(polygon1, polygon2)
                    if iou >= iou_threshold:
                        need_save[index2] = False
        new_info = deepcopy(self)
        new_info['labels'] = [label for label, save in zip(self['labels'], need_save) if save]
        new_info['polygons'] = [polygon for polygon, save in zip(self['polygons'], need_save) if save]
        new_info['scores'] = [score for score, save in zip(self['scores'], need_save) if save]
        return new_info

    def crop(self, box_size=None):
        from pyjvl.core.utilities.propertys import get_polygon_area

        def _clip_polygon(polygon, x_min, y_min, x_max, y_max):
            new_polygon = deepcopy(polygon)
            new_polygon[:, 0] = new_polygon[:, 0].clip(x_min, x_max)
            new_polygon[:, 1] = new_polygon[:, 1].clip(y_min, y_max)
            area = get_polygon_area(new_polygon)
            if area > 0:
                return new_polygon
            return None

        if box_size is None:
            box_size = [0, 0, self.image_size[1], self.image_size[0]]

        new_info = deepcopy(self)
        new_polygons = []
        new_scores = []
        new_labels = []
        x_min, y_min, x_max, y_max = box_size
        for label, score, polygon in zip(self['labels'], self['scores'], self['polygons']):
            new_polygon = _clip_polygon(polygon, x_min, y_min, x_max, y_max)
            if new_polygon is not None:
                new_polygons.append(new_polygon)
                new_labels.append(label)
                new_scores.append(score)
        new_info['polygons'] = new_polygons
        new_info['scores'] = new_scores
        new_info['labels'] = new_labels
        return new_info

    def offset(self, xy):
        new_info = deepcopy(self)
        xy = np.array(xy)
        new_info['polygons'] = [polygon + xy for polygon in self['polygons']]
        return new_info

    def scale(self, ratio):
        new_info = deepcopy(self)
        ratio = np.array(ratio)
        new_info['polygons'] = [polygon * ratio for polygon in self['polygons']]
        return new_info

    def get_propertys(self):
        propertys_list = ['center_x', 'center_y', 'area', 'perimeter', 'compactness', 'circularity']
        propertys_dict = {}
        for key in propertys_list:
            propertys_dict[key] = []
        for index, polygon in enumerate(self['polygons']):
            center = get_polygon_center(polygon)
            perimeter = get_polygon_perimeter(polygon)
            area = get_polygon_area(polygon)
            propertys_dict['center_x'].append(center[0])
            propertys_dict['center_y'].append(center[1])
            propertys_dict['perimeter'].append(perimeter)
            propertys_dict['compactness'].append(get_compactness(area, perimeter))
            propertys_dict['circularity'].append(get_polygon_circularity(polygon, area, center))
            propertys_dict['area'].append(area)
        return propertys_dict

    def to_anomaly(self):
        ''' convert to AnomalyLabelInfo
        '''
        labels = []
        regions = []
        for label, polygon in zip(self['labels'], self['polygons']):
            labels.append('bad')
            regions.append(mask_to_rle(polygon_to_mask(polygon)))

        info = AnomalyLabelInfo({'labels': labels, 'regions': regions})
        info.split_type = self.split_type
        info.image_size = self.image_size
        return info

    def sanity_check(self):
        super().sanity_check()
        assert 'polygons' in self
        assert isinstance(self['polygons'], list)
        for polygon in self['polygons']:
            assert isinstance(polygon, np.ndarray)
            for x, y in polygon:
                if x < 0 or y < 0:
                    raise Exception("the position of pixel coordinate is incorrect!"
                                    "\nplease check your polygon info carefully")


class SemanticSegmLabelInfo(BaseLabelInfo):
    '''
    SemanticSegm Label info for single image

    info['labels']:  ['apple',          'pear',           ...]
    info['regions']: [np.ndarray([[xs,xe,y], ...]), np.ndarray([[xs,xe,y], ...]), ...]
                    xs,xe,y: is pixel coordinates of x-start/x-end/y
            eg:

                  (Width=6)
                   012345      region is: xs, xe, y
                   ------               [ |   |   |
                 0|   **  | ------------> [3,  4,  0],
      (Height=4) 1| ***   | ------------> [1,  3,  1],
                 2|***    | ------------> [0,  2,  2]
                 3|      |
                   ------               ]

    info['scores'] = [None, 0.8, 0.7, ...]         predict scores
                        |
                        V
                None is ground_truth

    info.split_type is one of ['train', 'val', 'test']
    info.image_size is (H, W) or (H, W, C)
    '''

    FIFYTIONE_SCALE = 2

    def __init__(self, info=None):
        super().__init__(info)
        if 'labels' not in self:
            self['labels'] = []
        if 'regions' not in self:
            self['regions'] = []

    @classmethod
    def from_sample(cls, sample, labelset=None):
        '''
        read info from fiftyone sample
        '''
        info = super().from_sample(sample, labelset)
        gt_mask = sample.ground_truth.mask
        gt_mask = cv2.resize(gt_mask, (gt_mask.shape[1] * cls.FIFYTIONE_SCALE, gt_mask.shape[0] * cls.FIFYTIONE_SCALE),
                          interpolation=cv2.INTER_NEAREST)
        gt_mask = cls.from_c1_mask(gt_mask, labelset)
        gt_info = info.from_mask(gt_mask, labelset)

        return gt_info

    def to_sample(self, img_path, dataset_info=None):
        '''
        get fiftyone sample from info and img_path
        '''
        import fiftyone as fo
        assert dataset_info is not None
        sample = super().to_sample(img_path, dataset_info)
        ground_truth_info = self.get_ground_truth_info()
        predict_info = self.get_predict_info()
        labelset = dataset_info.labelset
        if len(predict_info['scores']) == 0:
            sample['conf'] = float(0)
        else:
            sample['conf'] = float(np.max(np.array(predict_info['scores'])).item())
        ground_truth_mask = self.to_c1_mask(ground_truth_info.to_mask(dataset_info.labelset))
        predict_mask = self.to_c1_mask(predict_info.to_mask(dataset_info.labelset))
        # scale should not be too large. if too big, may cause line-type (scratch) target to break into multiple pieces.
        scale = self.FIFYTIONE_SCALE
        if scale > 1:
            ground_truth_mask = cv2.resize(ground_truth_mask,
                                           (int(ground_truth_mask.shape[1] / scale),
                                            int(ground_truth_mask.shape[0] / scale)),
                                           interpolation=cv2.INTER_NEAREST)
            predict_mask = cv2.resize(predict_mask,
                                      (int(predict_mask.shape[1] / scale), int(predict_mask.shape[0] / scale)),
                                      interpolation=cv2.INTER_NEAREST)
        sample['labels'] = self['labels']
        sample['ground_truth'] = fo.Segmentation(mask=ground_truth_mask)
        sample["predictions"] = fo.Segmentation(mask=predict_mask)
        return sample

    @classmethod
    def to_c1_mask(cls, mask):
        """
        From (H, W, C) to (H, W)
        """
        gt_mask = mask & 0xFF
        pred_mask = mask >> 8

        H, W, C = mask.shape
        areas = np.count_nonzero(gt_mask.reshape(-1, C), axis=0)  # (C,)
        inds = np.argsort(areas)
        gt_tmp_mask = np.zeros((H, W), dtype=mask.dtype)
        # fill each cls's mask order by mask area
        for i in reversed(inds):
            gt_tmp_mask[gt_mask[..., i] != 0] = i

        areas = np.count_nonzero(pred_mask.reshape(-1, C), axis=0)  # (C,)
        inds = np.argsort(areas)
        pred_tmp_mask = np.zeros((H, W), dtype=mask.dtype)
        # fill each cls's mask order by mask area
        for i in reversed(inds):
            pred_tmp_mask[[..., i] != 0] = i

        # fill high and low position
        tmp_mask = gt_tmp_mask | pred_tmp_mask << 8
        return tmp_mask

    @classmethod
    def from_c1_mask(cls, mask, labelset):
        """
        From (H, W) to (H, W, C)
        """
        H, W = mask.shape[:2]
        gt_mask = mask & 0xFF
        pred_mask = mask >> 8

        gt_tmp_mask = np.zeros((H, W, len(labelset)), dtype=np.uint16)
        pred_tmp_mask = np.zeros((H, W, len(labelset)), dtype=np.uint16)
        for i in range(len(labelset)):
            gt_tmp_mask[..., i] = gt_mask == i
            pred_tmp_mask[..., i] = pred_mask == i

        target_mask = gt_tmp_mask | pred_tmp_mask << 8
        return target_mask

    def to_mask(self, labelset, mask_size=None, offset_predict=False):
        '''
        get mask from info and dataset_info

        mask (np.ndarray, np.uint16): (H, W, C)
        mask_size (H, W)
        '''
        if mask_size is None:
            mask_size = (self.image_size[0], self.image_size[1])
        tmp_mask = np.zeros((*mask_size, len(labelset)), dtype=np.uint16)
        fg_mask = np.zeros(mask_size, dtype=np.uint16)
        for label, region, score in zip(self['labels'], self['regions'], self['scores']):
            mask = rle_to_mask(region, mask_size)
            label_idx = labelset.index(label)
            val = label_idx
            if offset_predict and score is not None:
                val = label_idx << 8  # make sure predict label is on the left of uint16 data buffer
            else:
                fg_mask[mask != 0] = 1
            tmp_mask[..., label_idx][mask != 0] |= val

        # fill bg_mask
        tmp_mask[..., 0] = 1 - fg_mask
        return tmp_mask

    def from_mask(self, mask, labelset):
        '''
        mask (np.ndarray, np.uint16): (H, W, C)
        get info from mask and dataset_info
        '''
        labels = []
        regions = []
        scores = []
        info = deepcopy(self)
        label_idxs = list(range(1, len(labelset)))

        pred_scores_map = dict()
        for l in labelset:
            _scores = [_s for _l, _s in zip(self['labels'], self['scores'])
                       if l == l and _s != None]
            if _scores:
                pred_scores_map[l] = max(_scores)
            else:
                pred_scores_map[l] = None

        for label_idx in label_idxs:
            lbl_mask = mask[..., label_idx]  # (H, W)

            pre_mask = lbl_mask >> 8
            lbl_mask = lbl_mask & 0xFF

            label = labelset[label_idx]

            if label_idx in lbl_mask:
                region = mask_to_rle(lbl_mask == label_idx)
                score = None
                labels.append(label)
                regions.append(region)
                scores.append(score)

            # if predict exist
            if label_idx in pre_mask:
                region = mask_to_rle(label_idx == pre_mask)
                score = pred_scores_map[label]
                labels.append(label)
                regions.append(region)
                scores.append(score)

        info['labels'] = labels
        info['regions'] = regions
        info['scores'] = scores
        return info

    def to_tensor(self, img_w, img_h):
        info_t = deepcopy(self)
        return info_t

    def do_imgaug_tfm(self, tfm, ori_img_shape, tfm_img_shape, labelset):
        '''
        tfm: imgaug.augmenters
        ori_img_shape: (H, W, C)
        tfm_img_shape: (H, W, C)
        '''
        from imgaug.augmentables.segmaps import SegmentationMapsOnImage
        img_h, img_w = ori_img_shape[:2]
        mask = self.to_mask(labelset, (img_h, img_w), offset_predict=True)
        segmap = SegmentationMapsOnImage(mask, shape=mask.shape)
        segmap_aug = tfm(segmentation_maps=segmap)
        mask = segmap_aug.get_arr()
        info = self.from_mask(mask, labelset)
        return info

    def crop(self, box_size=None):
        raise NotImplementedError

    def offset(self, xy):
        raise NotImplementedError

    def scale(self, ratio):
        raise NotImplementedError

    def get_propertys(self):
        propertys_list = ['center_x', 'center_y', 'area']
        propertys_dict = {}
        for key in propertys_list:
            propertys_dict[key] = []
        for index, region in enumerate(self['regions']):
            center = get_region_center(region)
            area = get_region_area(region)
            propertys_dict['center_x'].append(center[0])
            propertys_dict['center_y'].append(center[1])
            propertys_dict['area'].append(area)
        return propertys_dict

    def to_anomaly(self):
        ''' convert to AnomalyLabelInfo
        '''
        labels = []
        regions = []
        for label, region in zip(self['labels'], self['regions']):
            labels.append('bad')
            regions.append(region)

        info = AnomalyLabelInfo({'labels': labels, 'regions': regions})
        info.split_type = self.split_type
        info.image_size = self.image_size
        return info

    def sanity_check(self):
        super().sanity_check()
        assert 'regions' in self
        assert isinstance(self['regions'], list)
        for regions in self['regions']:
            assert isinstance(regions, np.ndarray)
            for xs, xe, y in regions:
                if xs < 0 or xe < 0 or y < 0:
                    raise Exception("the position of regions is incorrect!"
                                    "\nplease check your region info carefully")


class AnomalyLabelInfo(SemanticSegmLabelInfo):
    '''
    Anomaly Label info for single image
    '''

    def sanity_check(self):
        super().sanity_check()
        for label in self['labels']:
            if label not in ['background', 'bad']:
                raise Exception("The label for anomaly detection is incorrect!"
                                "\nplease check your label info carefully")

    def to_classification(self):
        ground_truth_info = self.get_ground_truth_info()
        predict_info = self.get_predict_info()
        if len(ground_truth_info['labels']) == 0:
            ground_truth = 'good'
        else:
            ground_truth = 'bad'
        bad_conf = 0
        if 'bad' in predict_info['labels']:
            bad_conf = round(np.max(np.array(predict_info['scores'])).item(), 3)
        class_info = ClassificationLabelInfo(
            {'labels': [ground_truth, 'good', 'bad'], 'scores': [None, 1 - bad_conf, bad_conf]})
        class_info.split_type = self.split_type
        return class_info

    def to_objdetection(self, ignore_box=True):
        ground_truth_info = self.get_ground_truth_info()
        predict_info = self.get_predict_info()
        if ignore_box:
            box = [0, 0, self.image_size[1], self.image_size[0]]
            if len(ground_truth_info['labels']) != 0:
                new_labels = ['bad']
                new_scores = [None]
                new_boxes = [box]
            else:
                new_labels = []
                new_scores = []
                new_boxes = []
            if 'bad' in predict_info['labels']:
                bad_conf = round(np.max(np.array(predict_info['scores'])).item(), 3)
                new_labels.append('bad')
                new_scores.append(bad_conf)
                new_boxes.append(box)
            detection_info = ObjDetectionLabelInfo({'labels': new_labels, 'scores': new_scores, 'boxes': new_boxes})
            detection_info.split_type = self.split_type
        else:
            raise NotImplementedError
        return detection_info


class BaseLabelInfoList(list):
    def sanity_check(self):
        for item in tqdm(self, leave=False, desc='sanity check:', delay=1):
            item.sanity_check()

    def merge(self, other):
        assert len(self) == len(other)
        assert self.__class__.__name__ == other.__class__.__name__
        for index in range(len(self)):
            self[index] = self[index] + other[index]

    def __add__(self, other):
        return self.__class__(list(deepcopy(self)) + list(deepcopy(other)))

    def labels(self):
        labels = []
        for info in self:
            gt_labels = info['labels']
            if gt_labels:
                labels += gt_labels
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

    def tfm(self, func):
        new = deepcopy(self)
        for i in range(len(new)):
            new[i] = new[i].tfm(func)
        return new

    def filter(self, func):
        new = deepcopy(self)
        for i in range(len(new)):
            new[i] = new[i].filter(func)
        return new

    def get_ground_truth_infos(self):
        return self.filter(lambda item: item['score'] is None)

    def get_predict_infos(self):
        return self.filter(lambda item: item['score'] is not None)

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
        select the best allocation method for each sample according to the ratio with the target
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
            ground_truth_info = info.get_ground_truth_info()
            for label in ground_truth_info['labels']:
                mat[class_name_array.index(label)][index] += 1
            if len(ground_truth_info['labels']) == 0:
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

    def show_dist(self, with_pred=False):
        '''
        X is Label Name,
        Y is Label Count,
        Color is Split Type,
        :param with_pred: bool.
            False(default): only show GroundTruth distribution (info['score'] is None.)
            True: only show predicted distribution with ":PRED". ['GT'] -> ['GT:PRED'] (info['score'] is not None.)
        '''
        import plotly.express as px
        import pandas as pd
        count_dict = {}
        for info in self:
            if with_pred:
                info = info.tfm(tfm_pred_label)
                labels = info['labels']
            else:
                labels = info.get_ground_truth_info()['labels']
            split_type = info.split_type
            if not labels:
                labels = ['background']
            for label in labels:
                if label not in count_dict.keys():
                    count_dict[label] = {'train': 0, 'val': 0, 'test': 0}
                count_dict[label][split_type] += 1
        data = pd.DataFrame(count_dict).T
        data['labels'] = data.index
        data['total_count'] = data['train'] + data['val'] + data['test']
        data = data.sort_values('total_count', ascending=False)
        fig = px.bar(data, x="labels", y=["train", "val", "test"])
        fig.show()

    def to_dataframe(self):
        import pandas as pd
        from tqdm.contrib import tenumerate
        base_list = ['img_idx', 'label_idx', 'label', 'score', 'split_type', 'if_predict', 'constant']
        base_dict = {}
        for key in base_list:
            base_dict[key] = []
        for index, info in tenumerate(self, leave=False, desc='Statistical Information:', delay=1):
            predict_count = 0
            for index2, (label, score) in enumerate(zip(info['labels'], info['scores'])):
                predict_scores = [i for i in info['scores'] if i is not None]
                max_predict_scores = 1
                if len(predict_scores) != 0:
                    max_predict_scores = max(predict_scores)
                if score is not None and self.is_multi_label():
                    predict_count += 1
                    base_dict['label'].append('P:' + label)
                    base_dict['label_idx'].append(-1 * predict_count)
                    base_dict['if_predict'].append('True')
                    base_dict['score'].append(info['scores'][index2])
                    base_dict['img_idx'].append(index)
                    base_dict['split_type'].append(info.split_type)
                    base_dict['constant'].append(1)
                elif score is not None and not self.is_multi_label():
                    if score == max_predict_scores:
                        predict_count += 1
                        base_dict['label'].append('P:' + label)
                        base_dict['label_idx'].append(-1 * predict_count)
                        base_dict['if_predict'].append('True')
                        base_dict['score'].append(info['scores'][index2])
                        base_dict['img_idx'].append(index)
                        base_dict['split_type'].append(info.split_type)
                        base_dict['constant'].append(1)
                else:
                    base_dict['label'].append(label)
                    base_dict['label_idx'].append(index2)
                    base_dict['if_predict'].append('False')
                    base_dict['score'].append(1)
                    base_dict['img_idx'].append(index)
                    base_dict['split_type'].append(info.split_type)
                    base_dict['constant'].append(1)
        pd_data = pd.DataFrame.from_dict(base_dict)
        extra_dict = {}
        for info in self:
            property_dict = info.get_propertys()
            if property_dict is None:
                break
            for key in property_dict.keys():
                if key not in extra_dict:
                    extra_dict[key] = property_dict[key]
                else:
                    extra_dict[key] = extra_dict[key] + property_dict[key]
        if len(extra_dict.keys()) == 0:
            return pd_data
        else:
            extra_dataframe = pd.DataFrame.from_dict(extra_dict)
            for columns in extra_dataframe:
                pd_data[columns] = extra_dataframe[columns]
        return pd_data

    def nms(self, iou_threshold=0.5, fields='all'):
        '''
        iou_threshold (float): limit 0-1
        fields (str): one of ['all', 'predict', 'ground_truth']
        '''
        return self.__class__([info.nms(iou_threshold, fields=fields) for info in self])

    def crop(self, box_size=None):
        '''
        box_size (list): [left, top, right, bottom] default [0, 0, img_width, img_height] 
        '''
        return self.__class__([info.crop(box_size) for info in self])

    def offset(self, xy):
        '''
        xy (list): [offset_x, offset_y]
        '''
        return self.__class__([info.offset(xy) for info in self])

    def scale(self, ratio):
        '''
        ratio (list or float): [ratio_x, ratio_y] or float 
        '''
        return self.__class__([info.scale(ratio) for info in self])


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
            ground_truth_info = info.get_ground_truth_info()
            if len(ground_truth_info['labels']) > 1:
                return True
        return False


class ObjDetectionLabelInfoList(BaseLabelInfoList):
    ''' ObjDetection infos for ObjDetectionDataset
    '''

    def __init__(self, info_list):
        super().__init__([ObjDetectionLabelInfo(info) for info in info_list])


class ObjDetectionOrientedLabelInfoList(BaseLabelInfoList):
    ''' ObjDetectionOriented infos for ObjDetectionOrientedDataset
    '''

    def __init__(self, info_list):
        super().__init__([ObjDetectionOrientedLabelInfo(info) for info in info_list])


class InstanceSegmLabelInfoList(BaseLabelInfoList):
    ''' InstanceSegm infos for InstanceSegmDataset
    '''

    def __init__(self, info_list):
        super().__init__([InstanceSegmLabelInfo(info) for info in info_list])


class SemanticSegmLabelInfoList(BaseLabelInfoList):
    ''' SemanticSegm infos for SemanticSegmDataset
    '''

    def __init__(self, info_list):
        super().__init__([SemanticSegmLabelInfo(info) for info in info_list])

    def labels(self):
        labels = ['background']
        for info in self:
            labels += info['labels']
        return labels


class AnomalyLabelInfoList(SemanticSegmLabelInfoList):
    ''' Anomaly infos for AnomalyDataset
    '''

    def __init__(self, info_list):
        super(SemanticSegmLabelInfoList, self).__init__([AnomalyLabelInfo(info) for info in info_list])

    def to_classification(self):
        ''' convert to ClassificationLabelInfos
        '''
        infos = []
        for info in self:
            class_info = info.to_classification()
            infos.append(class_info)
        return ClassificationLabelInfoList(infos)

    def to_objdetection(self, ignore_box=True):
        ''' convert to ObjDetectionLabelInfos
        '''
        infos = []
        for info in self:
            detection_info = info.to_objdetection(ignore_box=ignore_box)
            infos.append(detection_info)
        return ObjDetectionLabelInfoList(infos)
