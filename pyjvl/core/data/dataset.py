'''
Copyright (C) 2022 JABIL

'''
from pathlib import Path
from ..utilities import *
from .label_info import *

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

        self.to_tensor_tfm = None

        self.train_tensor_tfms = list()
        self.valid_tensor_tfms = list()

    def set_color_mode(self, color_mode):
        self.color_mode = color_mode

    def random_split(self, train_pct=0.6, valid_pct=0.2, test_pct='auto'):
        assert train_pct + valid_pct <= 1.0

    def split_by_func(self, func):
        pass

    def update(self, other):
        pass

    def __add__(self, other):
        pass

    def __len__(self):
        '''
        return the number of items in this dataset
        '''
        return len(self.imgs)

    def __getitem__(self, idx):
        '''
        a.__getitem__[idx] <==> a[idx]

        return img and info after transform
        '''
        img, info = self.imgs[idx], self.infos[idx]
        img_path = None
        if isinstance(img, (str, Path)):
            img_path = img
            img = open_img(img_path, self.color_mode)
        img, info = self._do_numpy_tfms(img, info, idx, img_path)
        img_t, info_t = self._to_tensor(img, info)
        img_t, info_t = self._do_tensor_tfms(img_t, info_t)
        return img_t, info_t

    def labelset(self):
        '''
        return labelset
        '''
        return self.infos.labelset()

    def filter_by_func(self, func):
        pass

    def find_idxs(self, func):
        pass

    def filter_by_idxs(self, idxs):
        pass

    def sorted(self, func=None, reverse=False):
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
        raise NotImplementedError

    def to_dltp(self, path):
        raise NotImplementedError

    def data_module(self, bs=8, num_workers=4, batch_sampler='balance',
                    train_batch_tfms=None, valid_batch_tfms=None):
        pass

    def set_numpy_tfms(self, train_tfms, valid_tfms):
        '''
        set tfms for numpy format
        '''
        # TODO: tfms validity check
        self.train_numpy_tfms = train_tfms
        self.valid_numpy_tfms = valid_tfms

    def get_numpy_tfms(self):
        return (self.train_numpy_tfms, self.valid_numpy_tfms)

    def set_to_tensor_tfm(self, to_tensor_tfm):
        '''
        to_tensor_tfm (callable):
            eg: def to_tensor_tfm(img, info, labelset):
                    from torchvision.transforms.functional import to_tensor
                    img_t = to_tensor(img)
                    ...
                    return img_t, info_t
        '''
        # TODO: to_tensor_tfm validity check
        self.to_tensor_tfm = to_tensor_tfm

    def set_tensor_tfms(self, train_tfms, valid_tfms):
        '''
        set tfms for pytorch tensor format
        '''
        # TODO: tfms validity check
        self.train_tensor_tfms = train_tfms
        self.valid_tensor_tfms = valid_tfms

    def get_tensor_tfms(self):
        return (self.train_tensor_tfms, self.valid_tensor_tfms)

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_numpy_tfms(self, img, info, idx, img_path):
        tfms = self.train_numpy_tfms if info.split_type == 'train' else self.valid_numpy_tfms
        for tfm in tfms:
            if hasattr(tfm, '__module__'):
                if tfm.__module__.startswith('imgaug.'):
                    img, info = self._do_imgaug_tfm(img, info, tfm)
                    continue
                elif tfm.__module__.startswith('albumentations.'):
                    img, info = self._do_albumentations_tfm(img, info, tfm)
                    continue
            if hasattr(tfm, '__code__'):
                if tfm.__code__.co_argcount == 1:
                    img = tfm(img)
                    continue
                elif tfm.__code__.co_argcount == 2:
                    img, info = tfm(img, info)
                    continue
            img, info = tfm(img, info, idx, img_path)
        return img, info

    def _to_tensor(self, img, info):
        labelset = self.infos.labelset()
        img_t, info_t = self.to_tensor_tfm(img, info, labelset)
        return img_t, info_t

    def _do_tensor_tfms(self, img_t, info_t):
        tfms = self.train_tensor_tfms if info.split_type == 'train' else self.valid_tensor_tfms
        for tfm in tfms:
            img_t, info_t = tfm(img_t, info_t)
        return img_t, info_t

    def show(self, idxs=None):
        raise NotImplementedError

    def show_dist(self):
        self.infos.show_dist()


class ClassificationDataset(BaseDataset):
    def __init__(self, imgs, infos=None, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = ClassificationLabelInfoList(self.infos)
        self.to_tensor_tfm = None

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError

    def info_from_folder(self, k=-1):
        return self.info_from_func(lambda img_path: {'label': img_path.parent.parts[k]})

    @classmethod
    def from_dltp(cls, path):
        raise NotImplementedError

    def to_dltp(self, path):
        raise NotImplementedError


class ObjDetectionDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = ObjDetectionLabelInfoList(self.infos)
        self.to_tensor_tfm = None

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError

    @classmethod
    def from_dltp(cls, path):
        raise NotImplementedError

    def to_dltp(self, path):
        raise NotImplementedError


class ObjDetectionOrientedDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = ObjDetectionOrientedLabelInfoList(self.infos)
        self.to_tensor_tfm = None

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError

    @classmethod
    def from_dltp(cls, path):
        raise NotImplementedError

    def to_dltp(self, path):
        raise NotImplementedError


class InstanceSegmDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = InstanceSegmLabelInfoList(self.infos)
        self.to_tensor_tfm = None

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError

    @classmethod
    def from_dltp(cls, path):
        raise NotImplementedError

    def to_dltp(self, path):
        raise NotImplementedError


class SemanticSegmDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = SemanticSegmLabelInfoList(self.infos)
        self.to_tensor_tfm = None

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError

    @classmethod
    def from_dltp(cls, path):
        raise NotImplementedError

    def to_dltp(self, path):
        raise NotImplementedError
