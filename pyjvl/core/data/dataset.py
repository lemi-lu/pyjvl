'''
Copyright (C) 2022 JABIL

'''

__all__ = ['ClassificationDataset', 'ObjDetectionDataset',
           'ObjDetectionOrientedDataset', 'InstanceSegmDataset',
           'SemanticSegmDataset']

class BaseDataset:
    '''
    Dataset management class for all task types.
    (classification, obj_detection, obj_detection_oriented,
    instance_segmentation, semantic_segmentation).
    '''
    def __init__(self, imgs, infos, color_mode=None):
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
        self.imgs = imgs
        self.infos = infos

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

    def from_folders(self, folders):
        pass

    def info_from_func(self, func):
        pass

    def from_dltp(self, path):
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
    def __init__(self, imgs, infos, color_mode=None):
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
