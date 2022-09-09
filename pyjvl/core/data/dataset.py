'''
Copyright (C) 2022 JABIL

'''
import numpy as np
from pathlib import Path
from copy import deepcopy
from torchvision.transforms.functional import to_tensor
from ..utilities import *
from .label_info import *
from ..evaluation import *

__all__ = ['ClassificationDataset', 'ObjDetectionDataset',
           'ObjDetectionOrientedDataset', 'InstanceSegmDataset',
           'SemanticSegmDataset']


class BaseDataset:
    '''
    Base Dataset management class for all task types.
    (classification, obj_detection, obj_detection_oriented,
    instance_segmentation, semantic_segmentation).
    '''
    info_class = BaseLabelInfo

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
        predict_infos: same as infos
        color_mode: one of [None, 'L', 'RGB']
        '''
        assert imgs is not None

        if len(imgs) > 0 and isinstance(imgs[0], str):
            imgs = [Path(img) for img in imgs]
        if isinstance(imgs, tuple):
            imgs = list(imgs)
        self.imgs = imgs
        self.predict_infos = None

        if infos is None:
            infos = [None] * len(imgs)
        self.infos = infos
        self.predict_infos = None

        assert len(self.imgs) == len(self.infos)

        self.color_mode = color_mode

        self.train_numpy_tfms = list()
        self.val_numpy_tfms = list()

        self.train_tensor_tfms = list()
        self.val_tensor_tfms = list()

    def update_infos_image_size(self):
        for i, img in enumerate(self.imgs):
            if hasattr(img, 'shape'):
                self.infos[i].image_size = img.shape
            else:
                self.infos[i].image_size = get_img_shape(img)

    def set_color_mode(self, color_mode):
        self.color_mode = color_mode

    def filter_by_fiftyone_selected(self):
        from pathlib import Path
        from ..integrations.fiftyone.utils import get_session, get_session_info
        session = get_session()
        idxs = []
        if session.view is None:
            raise ValueError("No data is selected, please select data in fiftyone first")
        for sample in session.view:
            idx = self.imgs.index(Path(sample.filepath))
            idxs.append(idx)
        new_dataset = self.filter_by_idxs(idxs)
        return new_dataset

    def update_from_dltp(self, dltp_path):
        new_dataset = self.from_dltp(dltp_path)
        for img, info in zip(new_dataset.imgs, new_dataset.infos):
            self.infos[self.imgs.index(img)] = info
        self.show()

    def random_split(self, train_pct=0.6, val_pct=0.2):
        '''
        The data set will be divided into three parts: train | val | test
        train_pct and val_pct is proportion of training sets and val sets
        test_pct is decided by train_pct and val_pct: test_pct = 1 - train_pct - val_pct
        '''
        assert train_pct + val_pct <= 1.0
        self.infos.random_split(train_pct=train_pct, val_pct=val_pct)

    def _get_base_item(self, idx):
        item = {}
        item['img_path'] = self.imgs[idx]
        item['info'] = self.infos[idx]
        item['index'] = idx
        item['predict_info'] = None
        if self.predict_infos is not None:
            item['predict_info'] = self.predict_infos[idx]
        return item

    def split_by_func(self, func):
        '''
        divide training sets according to user-defined functions
        ie: func(item):
                return random.choice(['train', 'val', 'test'])
        '''
        for i in range(len(self)):
            info = self.infos[i]
            info.split_type = func(self._get_base_item(i))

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

        return item (dict):
            {'img': img,
             'info': info,
             'index': index,
             'img_path': img_path,
             'predict_info': pinfo,
             ...}
        '''
        img = self.imgs[idx]
        if isinstance(img, (str, Path)):
            img = open_img(img, self.color_mode)
        item = self._get_base_item(idx)
        item = deepcopy(item)
        item['img'] = img
        item = self._do_numpy_tfms(item)
        item_t = self._to_tensor(item)
        item_t = self._do_tensor_tfms(item_t)
        return item_t

    def labelset(self):
        '''
        return labelset
        '''
        return self.infos.labelset()

    def img_channel(self):
        if self.color_mode is None:
            img_shape = get_img_shape(self.imgs[0])
            if len(img_shape) == 2:
                return 1
            return img_shape[-1]
        return len(self.color_mode)

    def dataset_info(self, mutli_label=None):
        from .dataset_info import DatasetInfo
        if mutli_label is None:
            mutli_label = self.infos.is_multi_label()
        dataset_info = DatasetInfo(self.labelset(), self.img_channel(), mutli_label)
        return dataset_info

    def filter_by_func(self, func):
        '''
        Filter a subdataset by a custom function.
        in:
            func (callable): return True for items that need to be retained.

                eg: def filter_func(item):
                        return item['info'].split_type == 'val'
        '''
        idxs = [i for i in range(len(self)) if func(self._get_base_item(i))]
        return self.filter_by_idxs(idxs)

    def filter_by_split_type(self, split_type):
        '''
        Filter a subdataset by split type

        in:
            split_type (str): one of ['train', 'val', 'test']
        '''
        assert split_type in ['train', 'val', 'test']

        data = self.filter_by_func(lambda item: item['info'].split_type == split_type)
        if len(data) == 0:
            print(f'{split_type} dataset is empty!')
        return data

    def find_idxs(self, func):
        ''' Find the image index by a custom function

        in:
            func (callable): return True for items that need to be retained.

                eg: def filter_func(item):
                        return item['info'].split_type == 'val'
        '''
        idxs = [i for i in range(len(self)) if func(self._get_base_item(i))]
        return idxs

    def filter_by_idxs(self, idxs):
        '''
        in:
            idxs (list): [1, 2, 5, ..]
        '''
        data = deepcopy(self)

        if idxs:
            imgs = [data.imgs[i] for i in idxs]
            infos = [data.infos[i] for i in idxs]
            data.imgs = list(imgs)
            data.infos = self.infos.__class__(infos)
            if data.predict_infos is not None:
                pinfos = [data.predict_infos[i] for i in idxs]
                data.predict_infos = self.predict_infos.__class__(pinfos)
        else:
            data.imgs.clear()
            data.infos.clear()
            if data.predict_infos is not None:
                data.predict_infos.clear()
        return data

    def sorted(self, func=None, reverse=False):
        ''' Return a new dataset containing all items from the iterable in ascending order.
            A custom function can be supplied to customize the sort order, and the
            reverse flag can be set to request the result in descending order.

            eg:
            def func(item):
                return osp.basename(item['img_path'])
        '''

        data = deepcopy(self)
        def _sort_func(i):
            if func is not None:
                return func(self._get_base_item(i))
            return self.imgs[i].name

        idxs = sorted(list(range(len(self))),  key=_sort_func, reverse=reverse)
        return self.filter_by_idxs(idxs)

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
        """
        this function aim at parsing the special sqlite dltp database, and import the imgs and infos

             :param path: please input the essential dltp database path name
         """
        from ..integrations.mvtec_dlp.utils import SqliteDltpParsing

        NAME_MATCH = {
            'CLASSIFICATION': 'ClassificationDataset',
            'OBJECT_DETECTION': 'ObjDetectionDataset',
            'OBJECT_DETECTION_RECT2': 'ObjDetectionOrientedDataset',
            'SEMANTIC_SEGMENTATION': 'SemanticSegmDataset',
            'INSTANCE_SEGMENTATION_RECT1': 'InstanceSegmDataset',
        }

        db_data = SqliteDltpParsing(path).obj_from_dltp()
        method = db_data['project']['method'][0]
        if NAME_MATCH[method] == cls.__name__:
            imgs, infos = SqliteDltpParsing(path).to_dataset()
            return cls(imgs, infos)
        else:
            raise Exception(f'Please use the class: {NAME_MATCH[method]} !!!')

    def to_dltp(self, path, parent_dltp_path=None, image_base_path_mode=1):
        """
        this function aim at generate the special sqlite dltp database, and export the imgs and infos

             :param path: please input the essential dltp database path name
             :param parent_dltp_path: please input the reference dltp path name
             :param image_base_path_mode: set a common base path for all images that are loaded from the same drive
                        (by changing the image base path ,the paths stored with the images are adapted accordingly
                        so that the images used by the project remain the same, if you want to use different, use the
                        relocate images button below)
                        Option params:  [1,2,3]
                            1 : image base path relative to the project folders (default)
                            2 : no image base path: all images are stored with their absolute paths
                            3 : absolute image base path
         """
        from ..integrations.mvtec_dlp.utils import SqliteDltpGenerator

        SqliteDltpGenerator(parent_dltp_path, self.imgs, self.infos).save(path, image_base_path_mode)

    def to_data_module(self, bs=8, num_workers=4, train_batch_sampler='balance',
                       train_batch_tfm=None, val_batch_tfm=None, **kwargs):
        '''
        convert to pytorch_lightning.LightningDataModule
        In:
            bs: batch_size
            num_workers: workers number
            batch_sampler: one of [None, 'balance']
            train_batch_tfm:
            val_batch_tfm:
        '''
        from .data_module import DefaultDataModule
        return DefaultDataModule(self, bs=bs, num_workers=num_workers,
                                 train_batch_sampler=train_batch_sampler,
                                 train_batch_tfm=train_batch_tfm, val_batch_tfm=val_batch_tfm, **kwargs)

    def set_numpy_tfms(self, train_tfms, val_tfms='same_as_train'):
        '''
        set tfms for numpy format

        tfms can be single tfm or list of tfm.

        supported tfm format:
            - callable: custom img and info transform
                    eg:  def resize(item):
                            item['img'] = cv2.resize(item['img'], (256, 256))
                            # item['info'] = resize_info_by_your_self(item['info'])
                            # if item['predict_info'] is not None:
                            #     item['predict_info'] = resize_info_by_your_self(item['predict_info'])
                            return item
                        tfms = [resize]
            - imgaug.augmenters: auto transform img and info
                    eg: import imgaug.augmenters as iaa
                        tfms = [iaa.Reisze((256, 256))]
            - albumentations.augmentations: auto transform img and info
                    eg: import albumentations as A
                        tfms = [A.Resize(256, 256)]
        '''
        # TODO: tfms vality check
        # if only single tfm, auto convert to tfms
        if not isinstance(train_tfms, (list, tuple)):
            train_tfms = [train_tfms]
        self.train_numpy_tfms = train_tfms

        if isinstance(val_tfms, str) and val_tfms == 'same_as_train':
            val_tfms = train_tfms
        if not isinstance(val_tfms, (list, tuple)):
            val_tfms = [val_tfms]
        self.val_numpy_tfms = val_tfms

    def get_numpy_tfms(self):
        return (self.train_numpy_tfms, self.val_numpy_tfms)

    def set_tensor_tfms(self, train_tfms, val_tfms='same_as_train'):
        '''
        set tfms for pytorch tensor format

        supported tfm format:
            - callable: custom img and info transform
                    eg:  def resize(img_t, info_t):
                            # img_t = resize_img_t_by_your_self(img_t)
                            # info_t = resize_info_by_your_self(info)
                            return img_t, info_t
                        tfms = [resize]
        '''
        # TODO: tfms vality check
        if not isinstance(train_tfms, (list, tuple)):
            train_tfms = [train_tfms]
        self.train_tensor_tfms = train_tfms

        if isinstance(val_tfms, str) and val_tfms == 'same_as_train':
            val_tfms = train_tfms
        if not isinstance(val_tfms, (list, tuple)):
            val_tfms = [val_tfms]
        self.val_tensor_tfms = val_tfms

    def get_tensor_tfms(self):
        return (self.train_tensor_tfms, self.val_tensor_tfms)

    def _do_imgaug_tfm(self, item, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, item, tfm):
        raise NotImplementedError

    def _do_numpy_tfms(self, item):
        info = item['info']
        tfms = self.train_numpy_tfms if info.split_type == 'train' else self.val_numpy_tfms
        for tfm in tfms:
            if hasattr(tfm, '__module__'):
                if tfm.__module__.startswith('imgaug.'):
                    item = self._do_imgaug_tfm(item, tfm)
                    continue
                elif tfm.__module__.startswith('albumentations.'):
                    item = self._do_albumentations_tfm(item, tfm)
                    continue
            if hasattr(tfm, '__code__'):
                assert tfm.__code__.co_argcount == 1
                item = tfm(item)
        return item

    def _to_tensor(self, item):
        ''' convert numpy format to torch.Tensor format
        '''
        item['img'] = to_tensor(item['img'].copy())
        c, h, w = item['img'].shape
        item['info'] = item['info'].to_tensor(w, h)
        if item['predict_info'] is not None:
            item['predict_info'] = item['predict_info'].to_tensor(w, h)
        return item

    def _do_tensor_tfms(self, item):
        info = item['info']
        tfms = self.train_tensor_tfms if info.split_type == 'train' else self.val_tensor_tfms
        for tfm in tfms:
            item = tfm(item)
        return item

    @classmethod
    def from_fiftyone(cls, dataset):
        '''
        dataset from fiftyone dataset
        '''
        imgs = []
        infos = BaseLabelInfoList([])
        labelset = dataset.classes['ground_truth']
        for sample in dataset:
            info = cls.info_class.from_sample(sample, labelset)
            infos.append(info)
            imgs.append(sample.filepath)
        dataset = cls(imgs, infos)
        return dataset

    def to_fiftyone(self, name=None, persistent=False, overwrite=True):
        '''
        dataset to fiftyone_dataset
        '''
        from datetime import datetime
        import fiftyone as fo

        now_time = datetime.now()
        if name is None:
            name = 'temp_' + now_time.strftime('%y.%m.%d.%H.%M.%S.%f')
        dataset = fo.Dataset(name, persistent=persistent, overwrite=overwrite)

        samples = []
        for dataset_name in fo.list_datasets():
            if dataset_name.startswith('temp_') and (
                    now_time - datetime.strptime(dataset_name[5:],
                                                 '%y.%m.%d.%H.%M.%S.%f')).total_seconds() >= 3600 * 24:
                fo.delete_dataset(dataset_name)

        if self.predict_infos is None:
            predict_infos = [None] * len(self.infos)
        else:
            predict_infos = self.predict_infos
        for img_path, info, predict_info in zip(self.imgs, self.infos, predict_infos):
            sample = info.to_sample(img_path, self.dataset_info(), predict_info)
            samples.append(sample)

        dataset.add_samples(samples)
        dataset.classes = {
            "ground_truth": self.labelset(),
            "predictions": self.labelset(),
        }
        return dataset

    def show(self, new=False):
        from datetime import datetime
        from ..integrations.fiftyone.utils import get_session, get_session_info
        session = get_session()
        now_time = datetime.now()
        name = 'temp_' + now_time.strftime('%y.%m.%d.%H.%M.%S.%f')
        dataset = self.to_fiftyone(name)
        session.dataset = dataset
        if new:
            session.show()
        else:
            print('''
                    If the window is not displayed, 
                    please click the link below to open it in a new window, 
                    or specify new=True to display it in jupyter
                    ''')
            print(get_session_info())

    def show_dist(self):
        self.infos.show_dist()

    def vis(self, **kwargs):
        from .vis import DatasetVis
        return DatasetVis(self, **kwargs)


class ClassificationDataset(BaseDataset):
    '''
    Classification Dataset management class

    eg:
        data = ClassificationDataset.from_dltp('/path/of/classification_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = ClassificationLabelInfo

    def __init__(self, imgs, infos=None, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = ClassificationLabelInfoList(self.infos)
        self.update_infos_image_size()

    @classmethod
    def from_folders(cls, folders, label_level=-1, split_level=None, recurse=True, followlinks=True):
        '''
        in:
            folders (path or list of path):
                - '/path/of/img_dir'
                - ['/path/of/img_dir1', '/path/of/img_dir2']

            label_level (int) class name obtained by the label_level of the folder
            split_level (int) split type obtained by the split_level of the folder: ['train, val, test']:
            recurse (bool)
            followlinks (bool)
        '''
        if isinstance(folders, (list, tuple)):
            imgs = []
            for path in folders:
                imgs += list_imgs(path, recurse=recurse, followlinks=followlinks)
        else:
            imgs = list_imgs(folders, recurse=recurse, followlinks=followlinks)

        infos = ClassificationLabelInfoList([])
        for img in imgs:
            labels = []
            split_type = 'train'
            if label_level is not None:
                labels = [img.parent.parts[label_level]]
            if split_level is not None:
                split_type = img.parent.parts[split_level]
            label_info = ClassificationLabelInfo({'labels': labels})
            label_info.split_type = split_type
            infos.append(label_info)
        return cls(imgs, infos)

    def _do_imgaug_tfm(self, item, tfm):
        item['img'] = tfm.augment_image(item['img'])
        return item

    def _do_albumentations_tfm(self, item, tfm):
        item['img'] = tfm(image=item['img'])['image']
        return item

    def eval(self):
        if self.dataset_info().multi_label:
            return MultiClassificationEval(self)
        else:
            return SingleClassificationEval(self)


class ObjDetectionDataset(BaseDataset):
    '''
    ObjDetection Dataset management class

    eg:
        data = ObjDetectionDataset.from_dltp('/path/of/ObjDetection_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = ObjDetectionLabelInfo

    def __init__(self, imgs, infos=None, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = ObjDetectionLabelInfoList(self.infos)
        self.update_infos_image_size()

    def _do_imgaug_tfm(self, item, tfm):
        import imgaug
        import numpy as np
        img_shape = item['img'].shape
        tfm = tfm.to_deterministic()
        item['img'] = tfm.augment_images([item['img']])[0]
        item['info'] = item['info'].do_imgaug_tfm(tfm, img_shape)
        if item['predict_info'] is not None:
            item['predict_info'] = item['predict_info'].do_imgaug_tfm(tfm, img_shape)
        return item

    def _do_albumentations_tfm(self, item, tfm):
        import albumentations as A
        if isinstance(tfm, A.Compose):
            tfm = tfm.transforms
        else:
            tfm = [tfm]

        info = item['info']
        origin_info_keys = info.keys()
        pinfo = item['predict_info']

        info_fields = [k for k in info.keys() if k != 'boxes']
        # merge predict_info and info
        if pinfo is not None:
            origin_pinfo_keys = pinfo.keys()
            info_fields += [k for k in pinfo.keys() if k != 'boxes']
            info_fields = list(set(info_fields))
            for key in info_fields:
                if key not in info:
                    info[key] = [None] * len(info['labels'])
                if key not in pinfo:
                    pinfo[key] = [None] * len(pinfo['labels'])
            info_fields.append('is_predict')
            info['is_predict'] = [False] * len(info['labels'])
            pinfo['is_predict'] = [True] * len(pinfo['labels'])
            for key in info_fields:
                info[key] += pinfo[key]
            info['boxes'] += pinfo['boxes']

        # do tfm
        info['bboxes'] = info['boxes']
        tfm = A.Compose(tfm, bbox_params=A.BboxParams('pascal_voc',
                                                      label_fields=info_fields))
        result = tfm(image=item['img'], **info)
        item['img'] = result['image']
        for k, v in result.items():
            if k != 'image':
                info[k] = v

        info['boxes'] = [list(box) for box in info['bboxes']]
        info.pop('bboxes')

        # split info and predict_info
        if pinfo is not None:
            pinfo = deepcopy(info)
            is_predict_idxs = []
            is_not_predict_idxs = []
            for i, is_predict in enumerate(pinfo['is_predict']):
                if is_predict:
                    is_predict_idxs.append(i)
                else:
                    is_not_predict_idxs.append(i)
            for key in origin_pinfo_keys:
                pinfo[key] = [pinfo[key][i] for i in is_predict_idxs]
            for key in origin_info_keys:
                info[key] = [info[key][i] for i in is_not_predict_idxs]

        item['info'] = info
        item['predict_info'] = pinfo
        return item

    def eval(self):
        return ObjDetectionEval(self)


class ObjDetectionOrientedDataset(BaseDataset):
    '''
    ObjDetectionOriented Dataset management class

    eg:
        data = ObjDetectionOrientedDataset.from_dltp('/path/of/ObjDetectionOriented_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = ObjDetectionOrientedLabelInfo

    def __init__(self, imgs, infos=None, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = ObjDetectionOrientedLabelInfoList(self.infos)
        self.update_infos_image_size()

    def _do_imgaug_tfm(self, item, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, item, tfm):
        raise NotImplementedError

    def eval(self):
        return ObjDetectionOrientedEval(self)


class InstanceSegmDataset(BaseDataset):
    '''
    InstanceSegmentation Dataset management class

    eg:
        data = InstanceSegmDataset.from_dltp('/path/of/instancesegm_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = InstanceSegmLabelInfo

    def __init__(self, imgs, infos=None, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = InstanceSegmLabelInfoList(self.infos)
        self.update_infos_image_size()

    def _do_imgaug_tfm(self, item, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, item, tfm):
        raise NotImplementedError

    def eval(self):
        return InstanceSegmEval(self)


class SemanticSegmDataset(BaseDataset):
    '''
    SemanticSegmentation Dataset management class

    eg:
        data = SemanticSegmDataset.from_dltp('/path/of/semanticsegm_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = SemanticSegmLabelInfo

    def __init__(self, imgs, infos=None, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = SemanticSegmLabelInfoList(self.infos)
        self.update_infos_image_size()

    def _do_imgaug_tfm(self, item, tfm):
        img_shape = item['img'].shape
        labelset = self.labelset()
        tfm = tfm.to_deterministic()
        item['img'] = tfm.augment_images([item['img']])[0]
        item['info'] = item['info'].do_imgaug_tfm(tfm, img_shape, labelset)
        if item['predict_info'] is not None:
            item['predict_info'] = item['predict_info'].do_imgaug_tfm(tfm,
                    img_shape, labelset)
        return item

    def _do_albumentations_tfm(self, item, tfm):
        labelset = self.labelset()
        img_h, img_w = item['img'].shape[:2]
        mask = item['info'].to_mask(labelset, (img_h, img_w))
        if item['predict_info'] is not None:
            pmask = item['predict_info'].to_mask(labelset, (img_h, img_w))
            pmask = pmask << 8
            mask = pmask + mask
        transformed = tfm(image=item['img'], mask=mask)
        item['img'] = transformed['image']
        mask = transformed['mask']
        if item['predict_info'] is not None:
            pmask = mask.copy()
            pmask = pmask >> 8
            mask = mask & 0xff
            item['predict_info'] = item['predict_info'].from_mask(pmask, labelset)
        item['info'] = item['info'].from_mask(mask, labelset)
        return item

    def to_fiftyone(self, name=None, persistent=False, overwrite=True):
        dataset = super().to_fiftyone(name=name, persistent=persistent, overwrite=overwrite)
        mask_targets = {}
        for index, item in enumerate(self.labelset()):
            mask_targets[index] = item
        dataset.default_mask_targets = mask_targets
        dataset.mask_targets = {'ground_truth': mask_targets, 'predictions': mask_targets}
        return dataset

    def eval(self):
        return SemanticSegmEval(self)
