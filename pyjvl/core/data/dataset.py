'''
Copyright (C) 2022 JABIL

'''
from pathlib import Path
from ..utilties import *

__all__ = ['ClassificationDataset', 'ObjDetectionDataset',
           'ObjDetectionOrientedDataset', 'InstanceSegmDataset',
           'SemanticSegmDataset']


class BaseDataset:
    '''
    Dataset management class for all task types.
    (classification, obj_detection, obj_detection_oriented,
    instance_segmentation, semantic_segmentation).
    '''
    def __init__(self, imgs, infos=None, color_mode=None):
        '''
        imgs: list of imgs
            supported format:
                1. [img_path1, img_path2, ... img_pathN]
                2. [np.ndarray1, np.ndarray2, ... np.ndarrayN]

                # Time-sharing exposure usecase
                3. [[img_path11, img_path12, ...], [img_path21, img_path22, ...], .... [img_pathN1, img_pathN2, ...]]
                4. [[np.ndarray11, np.ndarray12, ...], [np.ndarray21, np.ndarray22, ...], ... [np.ndarrayN1, np.ndarrayN2, ...]]

        infos: one of (ClassificationLabelInfoList,
                       ObjDetectionLabelInfoList,
                       ObjDetectionOrientedLabelInfoList,
                       InstanceSegmLabelInfoList,
                       SemanticSegmLabelInfoList)

        color_mode: one of [None, 'L', 'RGB']
        '''
        assert imgs is not None

        if len(imgs) > 0 and isinstance(imgs[0], str):
            imgs = [Path(img) for img in imgs]
        self.imgs = imgs

        if infos is None:
            infos = [None] * len(imgs)
        self.infos = infos

        assert len(self.imgs) == len(self.infos)

        self.color_mode = color_mode

        self.train_numpy_tfms = list()
        self.valid_numpy_tfms = list()
        self.train_tensor_tfms = list()
        self.valid_tensor_tfms = list()
        self.train_batch_tensor_tfms = list()
        self.valid_batch_tensor_tfms = list()

    def set_color_mode(self, color_mode):
        self.color_mode = color_mode

    def random_split(self, train_pct=6, valid_pct=2, test_pct=2):
        pass

    def split(self, func):
        pass

    def update(self, other):
        pass

    def __add__(self, other)
        pass

    def __len__(self):
        pass

    def __getitem__(self, idx):
        pass

    def labelset(self):
        pass

    def filter(self, func):
        pass

    def find_idxs(self, func):
        pass

    def filter_by_idxs(self, idxs):
        pass

    def sorted(self, func, reverse=False):
        pass

    @classmethod
    def from_folders(cls, folders, recurse=True, followlinks=True):
        '''
        in:
            folders (path or list of path):
                - '/path/of/img_dir'
                - ['/path/of/img_dir1', '/path/of/img_dir2']

            recurse (bool)
            followlinks (bool)
        '''
        if isinstance(folders, (list, tuple)):
            imgs = []
            for path in folders:
                imgs += list_imgs(path, recurse=recurse, followlinks=followlinks)
        else:
            imgs = list_imgs(folders, recurse=True, followlinks=True)

        return cls(imgs)

    def info_from_func(self, func):
        ''' gen image info from cutsom function
        in:
            func (callable):
                eg:    def xx_info_func(img_path):
                           return img_path.parent.name
        '''
        info_list_class = self.infos.__class__
        info_list = [func(img) for img in self.imgs]
        self.infos = info_list_class(info_list)
        return self

    @classmethod
    def from_dltp(cls, path):
        pass

    def to_dltp(self, path, open_with_dlt=True):
        pass

    def data_module(self, bs=8, num_workers=4, batch_sampler='balance'):
        pass

    def set_numpy_tfms(self, train_tfms, valid_tfms):
        pass

    def get_numpy_tfms(self):
        pass

    def set_tensor_tfms(self, train_tfms, valid_tfms):
        pass

    def get_tensor_tfms(self):
        pass

    def set_tensor_batch_tfms(self, train_tfms, valid_tfms):
        pass

    def get_tensor_batch_tfms(self):
        pass

    def show(self, idxs=None):
        pass

    def show_tensor_batch(self):
        pass

    def show_dist(self):
        pass


class ClassificationDataset(BaseDataset):
    def __init__(self, imgs, infos=None, color_mode=None):
        super.__init__(imgs, infos, color_mode=color_mode)
        self.infos = ClassificationLabelInfoList(infos)


class ObjDetectionDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super.__init__(imgs, infos, color_mode=color_mode)
        self.infos = ObjDetectionLabelInfoList(infos)


class ObjDetectionOrientedDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super.__init__(imgs, infos, color_mode=color_mode)
        self.infos = ObjDetectionOrientedLabelInfoList(infos)


class InstanceSegmDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super.__init__(imgs, infos, color_mode=color_mode)
        self.infos = InstanceSegmLabelInfoList(infos)


class SemanticSegmDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super.__init__(imgs, infos, color_mode=color_mode)
        self.infos = SemanticSegmLabelInfoList(infos)
