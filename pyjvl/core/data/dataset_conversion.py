'''
Copyright (C) 2022 JABIL

'''

from ..utilities import *
from .label_info import *
from .dataset import *


class DatasetConversion:
    def __init__(self, dataset):
        self.dataset_dict = {'Classification': ClassificationDataset,
                             'ObjDetection': ObjDetectionDataset,
                             'ObjDetectionOriented': ObjDetectionOrientedDataset,
                             'InstanceSegm': InstanceSegmDataset,
                             'SemanticSegm': SemanticSegmDataset,
                             'Anomaly': AnomalyDataset}
        self.rot_flag = False
        self.reset(dataset)

    def reset(self, dataset):
        self.imgs = dataset.imgs
        self.dataset = dataset
        self.mulit_info = {'Classification': None,
                           'ObjDetection': None,
                           'ObjDetectionOriented': None,
                           'InstanceSegm': None,
                           'SemanticSegm': None,
                           'Anomaly': None}
        self.init_infos(dataset)

    def init_infos(self, dataset):
        class_name = dataset.__class__.__name__[:-7]
        if class_name in self.mulit_info.keys():
            self.mulit_info[class_name] = dataset.infos
        else:
            raise ValueError('UnKnow Dataset!')

    @classmethod
    def list_datatype(cls):
        return ['Classification', 'ObjDetection', 'ObjDetectionOriented', 'InstanceSegm', 'SemanticSegm', 'Anomaly']

    def obj2cls(self, infos):
        new_infos = []
        for info in infos:
            info = info.get_ground_truth_info()
            labels = list(set(info['labels']))
            new_info = ClassificationLabelInfo({'labels': labels, 'scores': [None] * len(labels)})
            new_info.split_type = info.split_type
            new_info.image_size = info.image_size
            new_infos.append(new_info)
        new_infos = ClassificationLabelInfoList(new_infos)
        self.mulit_info['Classification'] = new_infos
        return new_infos

    def anomaly2cls(self, infos):
        new_infos = infos.to_classification()
        self.mulit_info['Classification'] = new_infos
        return new_infos

    def ins2obj(self, infos):
        new_infos = []
        for info in infos:
            new_info = ObjDetectionLabelInfo(
                {'labels': info['labels'], 'boxes': [polygon_to_bbox(polygon) for polygon in info['polygons']],
                 'scores': info['scores']})
            new_info.split_type = info.split_type
            new_info.image_size = info.image_size
            new_infos.append(new_info)
        new_infos = ObjDetectionLabelInfoList(new_infos)
        self.mulit_info['ObjDetection'] = new_infos
        return new_infos

    def robj2obj(self, infos):
        new_infos = []
        for info in infos:
            new_info = ObjDetectionLabelInfo(
                {'labels': info['labels'], 'boxes': [rot_box_to_ltrb(rot_box) for rot_box in info['rot_boxes']],
                 'scores': info['scores']})
            new_info.split_type = info.split_type
            new_info.image_size = info.image_size
            new_infos.append(new_info)
        new_infos = ObjDetectionLabelInfoList(new_infos)
        self.mulit_info['ObjDetection'] = new_infos
        return new_infos

    def cls2obj(self, infos):
        new_infos = []
        for info in infos:
            new_info = ObjDetectionLabelInfo({'labels': info['labels'],
                                              'boxes': [
                                                  [0, 0, info.image_size[1], info.image_size[0]] * len(info['labels'])],
                                              'scores': info['scores']})
            new_info.split_type = info.split_type
            new_info.image_size = info.image_size
            new_infos.append(new_info)
        new_infos = ObjDetectionLabelInfoList(new_infos)
        self.mulit_info['ObjDetection'] = new_infos
        return new_infos

    def obj2robj(self, infos):
        new_infos = []
        for info in infos:
            new_info = ObjDetectionOrientedLabelInfo({'labels': info['labels'],
                                                      'rot_boxes': [ltrb_to_xywh(box) + [0] for box in info['boxes']],
                                                      'scores': info['scores']})
            new_info.split_type = info.split_type
            new_info.image_size = info.image_size
            new_infos.append(new_info)
        new_infos = ObjDetectionOrientedLabelInfoList(new_infos)
        self.mulit_info['ObjDetectionOriented'] = new_infos
        return new_infos

    def seg2ins(self, infos):
        new_infos = []
        for info in infos:
            img_shape = (info.image_size[0], info.image_size[1])
            new_info = InstanceSegmLabelInfo({'labels': info['labels'],
                                              'polygons': [mask_to_polygon(rle_to_mask(rle, img_shape)) for rle in
                                                           info['regions']],
                                              'scores': info['scores']})
            new_info.split_type = info.split_type
            new_info.image_size = info.image_size
            new_infos.append(new_info)
        new_infos = InstanceSegmLabelInfoList(new_infos)
        self.mulit_info['InstanceSegm'] = new_infos
        return new_infos

    def obj2anomaly(self, infos):
        new_infos = []
        for info in infos:
            new_info = info.to_anomaly()
            new_infos.append(new_info)
        new_infos = AnomalyLabelInfoList(new_infos)
        self.mulit_info['Anomaly'] = new_infos
        return new_infos

    def seg2anomaly(self, infos):
        new_infos = []
        for info in infos:
            new_info = info.to_anomaly()
            new_infos.append(new_info)
        new_infos = AnomalyLabelInfoList(new_infos)
        self.mulit_info['Anomaly'] = new_infos
        return new_infos

    def robj2ins(self, infos):
        new_infos = []
        for info in infos:
            new_info = InstanceSegmLabelInfo({'labels': info['labels'],
                                              'polygons': [rot_box_to_polygon(rot_box, flag=self.rot_flag) for rot_box in
                                                           info['rot_boxes']],
                                              'scores': info['scores']})
            new_info.split_type = info.split_type
            new_info.image_size = info.image_size
            new_infos.append(new_info)
        new_infos = InstanceSegmLabelInfoList(new_infos)
        self.mulit_info['InstanceSegm'] = new_infos
        return new_infos

    def anomaly2ins(self, infos):
        new_infos = self.seg2ins(SemanticSegmLabelInfoList(infos))
        self.mulit_info['InstanceSegm'] = new_infos
        return new_infos

    def anomaly2seg(self, infos):
        new_infos = SemanticSegmLabelInfoList(infos)
        self.mulit_info['SemanticSegm'] = new_infos
        return new_infos

    def ins2seg(self, infos):
        new_infos = []
        for info in infos:
            new_info = SemanticSegmLabelInfo({'labels': info['labels'],
                                              'regions': [mask_to_rle(polygon_to_mask(polygon)) for polygon in
                                                          info['polygons']],
                                              'scores': info['scores']})
            new_info.split_type = info.split_type
            new_info.image_size = info.image_size
            new_infos.append(new_info)
        new_infos = SemanticSegmLabelInfoList(new_infos)
        self.mulit_info['SemanticSegm'] = new_infos
        return new_infos

    def get_info(self, dataset_type):
        if self.mulit_info[dataset_type] is not None:
            return self.mulit_info[dataset_type]
        if dataset_type == 'Classification':
            if self.mulit_info['ObjDetection'] is not None:
                return self.obj2cls(self.mulit_info['ObjDetection'])
            elif self.mulit_info['Anomaly'] is not None:
                return self.anomaly2cls(self.mulit_info['Anomaly'])
            else:
                return self.obj2cls(self.get_info('ObjDetection'))
        elif dataset_type == 'ObjDetection':
            if self.mulit_info['InstanceSegm'] is not None:
                return self.ins2obj(self.mulit_info['InstanceSegm'])
            elif self.mulit_info['ObjDetectionOriented'] is not None:
                return self.robj2obj(self.mulit_info['ObjDetectionOriented'])
            elif self.mulit_info['Classification'] is not None:
                return self.cls2obj(self.mulit_info['Classification'])
            else:
                return self.ins2obj(self.get_info('InstanceSegm'))
        elif dataset_type == 'ObjDetectionOriented':
            return self.obj2robj(self.get_info('ObjDetection'))
        elif dataset_type == 'InstanceSegm':
            if self.mulit_info['SemanticSegm'] is not None:
                return self.seg2ins(self.mulit_info['SemanticSegm'])
            elif self.mulit_info['Anomaly'] is not None:
                return self.anomaly2ins(self.mulit_info['Anomaly'])
            elif self.mulit_info['ObjDetectionOriented'] is not None:
                return self.robj2ins(self.mulit_info['ObjDetectionOriented'])
            else:
                return self.robj2ins(self.get_info('ObjDetectionOriented'))
        elif dataset_type == 'SemanticSegm':
            if self.mulit_info['Anomaly'] is not None:
                return self.anomaly2seg(self.mulit_info['Anomaly'])
            elif self.mulit_info['InstanceSegm'] is not None:
                return self.ins2seg(self.mulit_info['InstanceSegm'])
            else:
                return self.ins2seg(self.get_info('InstanceSegm'))
        elif dataset_type == 'Anomaly':
            if self.mulit_info['ObjDetection'] is not None:
                return self.obj2anomaly(self.mulit_info['ObjDetection'])
            elif self.mulit_info['SemanticSegm'] is not None:
                return self.seg2anomaly(self.mulit_info['SemanticSegm'])
            else:
                return self.seg2anomaly(self.get_info('SemanticSegm'))
        else:
            raise ValueError('Unkonw dataset type! please select one of '
                             '[Classification, ObjDetection, ObjDetectionOriented, InstanceSegm, SemanticSegm, Anomaly]')

    def to_dataset(self, dataset_type, prefix=None):
        from copy import deepcopy
        infos = self.get_info(dataset_type)
        if prefix is None or dataset_type == 'Anomaly':
            new_dataset = self.dataset_dict[dataset_type](self.imgs, infos)
        else:
            new_infos = deepcopy(infos)
            for index in range(len(new_infos)):
                new_infos[index]['labels'] = [prefix + label for label in infos[index]['labels']]
            new_dataset = self.dataset_dict[dataset_type](self.imgs, new_infos)
        self.reset(self.dataset)
        return new_dataset
