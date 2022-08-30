'''
Copyright (C) 2022 JABIL

'''
from pathlib import Path
from copy import deepcopy
from torchvision.transforms.functional import to_tensor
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
        if isinstance(imgs, tuple):
            imgs = list(imgs)
        self.imgs = imgs

        if infos is None:
            infos = [None] * len(imgs)
        self.infos = infos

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

    def random_split(self, train_pct=0.6, val_pct=0.2):
        '''
        The data set will be divided into three parts: train | val | test
        train_pct and val_pct is proportion of training sets and val sets
        test_pct is decided by train_pct and val_pct: test_pct = 1 - train_pct - val_pct
        '''
        assert train_pct + val_pct <= 1.0
        self.infos.random_split(train_pct=train_pct, val_pct=val_pct)

    def split_by_func(self, func):
        '''
        divide training sets according to user-defined functions
        ie: func(img, info):
                return random.choice(['train', 'val', 'test'])
        '''
        for img, info in self.imgs, self.infos:
            info.split_type = func(img, info)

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
        info = deepcopy(info)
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
        '''
        Filter a subdataset by a custom function.
        in:
            func (callable): return True for items that need to be retained.

                eg: def filter_func(img_path, info):
                        return info.split_type == 'val'
        '''
        data = deepcopy(self)

        def _warp_func(item):
            return func(item[0], item[1])

        try:
            imgs, infos = zip(*filter(_warp_func, zip(data.imgs, data.infos)))
            data.imgs = list(imgs)
            data.infos = self.infos.__class__(infos)
        except ValueError:
            print('The number of items after filter is 0!')
            data.imgs.clear()
            data.infos.clear()
        return data

    def filter_by_split_type(self, split_type):
        '''
        Filter a subdataset by split type

        in:
            split_type (str): one of ['train', 'val', 'test']
        '''
        assert split_type in ['train', 'val', 'test']

        return self.filter_by_func(lambda _, info: info.split_type == split_type)

    def find_idxs(self, func):
        ''' Find the image index by a custom function

        in:
            func (callable): return True for items that need to be retained.

                eg: def filter_func(img_path, info):
                        return info.split_type == 'val'
        '''
        idxs = [i for i, (img_path, info) in enumerate(zip(self.imgs, self.infos))
                if func(img_path, info)]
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
        else:
            data.imgs.clear()
            data.infos.clear()
        return data


    def sorted(self, func=None, reverse=False):
        ''' Return a new dataset containing all items from the iterable in ascending order.
            A custom function can be supplied to customize the sort order, and the
            reverse flag can be set to request the result in descending order.

            eg:
            def func(img_path, info):
                return osp.basename(img_path)
        '''

        def _sort_func(item):
            if func:
                return func(item[0], item[1])
            return item[0].name

        data = deepcopy(self)
        imgs, infos = zip(*sorted(zip(self.imgs, self.infos), key=_sort_func, reverse=reverse))
        data.imgs = list(imgs)
        data.infos = self.infos.__class__(infos)
        return data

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
        self.update_infos_image_size()
        return self

    @classmethod
    def from_dltp(cls, path):
        """
        this function aim at parsing the special sqlite dltp database, and import the imgs and infos

             :param path: please input the essential dltp database path name
         """
        from ..integrations.mvtec_dlp.utils import SqliteDltpParsing

        imgs, infos = SqliteDltpParsing(path).to_dataset()

        return cls(imgs, infos)

    def to_dltp(self, path, parent_dltp_path=None):
        """
        this function aim at generate the special sqlite dltp database, and export the imgs and infos

             :param path: please input the essential dltp database path name
             :param parent_dltp_path: please input the reference dltp path name
         """
        from ..integrations.mvtec_dlp.utils import SqliteDltpGenerator

        SqliteDltpGenerator(parent_dltp_path, self.imgs, self.infos).save(path)

    @classmethod
    def from_fiftyone(cls, dataset):
        raise NotImplementedError

    def to_fiftyone(self, name):
        raise NotImplementedError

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

    def set_numpy_tfms(self, train_tfms, val_tfms):
        '''
        set tfms for numpy format
        '''
        # TODO: tfms vality check
        self.train_numpy_tfms = train_tfms
        self.val_numpy_tfms = val_tfms

    def get_numpy_tfms(self):
        return (self.train_numpy_tfms, self.val_numpy_tfms)

    def set_tensor_tfms(self, train_tfms, val_tfms):
        '''
        set tfms for pytorch tensor format
        '''
        # TODO: tfms vality check
        self.train_tensor_tfms = train_tfms
        self.val_tensor_tfms = val_tfms

    def get_tensor_tfms(self):
        return (self.train_tensor_tfms, self.val_tensor_tfms)

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_numpy_tfms(self, img, info, idx, img_path):
        tfms = self.train_numpy_tfms if info.split_type == 'train' else self.val_numpy_tfms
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
        ''' convert numpy format to torch.Tensor format
        '''
        img_t = to_tensor(img)
        c, h, w = img_t.shape
        info_t = info.to_tensor(w, h)
        return img_t, info_t

    def _do_tensor_tfms(self, img_t, info_t):
        tfms = self.train_tensor_tfms if info_t.split_type == 'train' else self.val_tensor_tfms
        for tfm in tfms:
            img_t, info_t = tfm(img_t, info_t)
        return img_t, info_t

    def show(self, port=5151):
        import fiftyone as fo
        import time
        now_time = time.time()
        name = 'temp_' + str(now_time)
        for dataset in fo.list_datasets():
            if dataset.startswith('temp') and now_time - float(dataset.split('_')[-1]) >= 3600 * 24:
                fo.delete_dataset(dataset)
        dataset = self.to_fiftyone(name)
        return fo.launch_app(dataset, port=port)

    def show_dist(self):
        self.infos.show_dist()

    def vis(self, **kwargs):
        from .vis import DatasetVis
        return DatasetVis(self, **kwargs)


class ClassificationDataset(BaseDataset):
    def __init__(self, imgs, infos=None, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = ClassificationLabelInfoList(self.infos)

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

    def to_fiftyone(self, name=None, persistent=False, overwrite=True):
        import fiftyone as fo
        dataset = fo.Dataset(name, persistent=persistent, overwrite=overwrite)
        for img_path, info in zip(self.imgs, self.infos):
            sample = fo.Sample(filepath=img_path)
            sample['tags'] = [info.split_type]
            sample['ground_truth'] = fo.Classifications(
                classifications=[fo.Classification(label=label, confidence=1) for label in info['labels']])
            dataset.add_sample(sample)
        return dataset

    @classmethod
    def from_fiftyone(cls, dataset):
        imgs = []
        infos = ClassificationLabelInfoList([])
        for index, item in enumerate(dataset):
            labels = []
            for i in item.ground_truth.classifications:
                labels.append(i.label)
            info = ClassificationLabelInfo({'labels': labels})
            for tag in item.tags:
                if tag in ['train', 'val', 'test']:
                    info.split_type = tag
                    break
            infos.append(info)
            imgs.append(item.filepath)
        dataset = cls(imgs, infos)
        return dataset

    def _do_imgaug_tfm(self, img, info, tfm):
        img = tfm.augment_image(img)
        return img, info

    def _do_albumentations_tfm(self, img, info, tfm):
        img = tfm(image=img)['image']
        return img, info

    def info_from_folder(self, k=-1):
        return self.info_from_func(lambda img_path: {'labels': [img_path.parent.parts[k]]})



class ObjDetectionDataset(BaseDataset):
    def __init__(self, imgs, infos=None, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = ObjDetectionLabelInfoList(self.infos)

    def _do_imgaug_tfm(self, img, info, tfm):
        import imgaug
        img_shape = img.shape
        tfm = tfm.to_deterministic()
        img = tfm.augment_images([img])[0]
        if info['labels']:
            xyxy_arr = np.array([box for box in info['bboxes']], dtype=np.float32)
            bbs = imgaug.BoundingBoxesOnImage.from_xyxy_array(xyxy_arr, shape=img_shape)
            bbs = aug.augment_bounding_boxes([bbs])[0]
            bbs_keep = bbs.remove_out_of_image_fraction(0.5)
            valid_mask = [i for i, box in enumerate(bbs.bounding_boxes) if box in bbs_keep.bounding_boxes]
            bbs_keep = bbs_keep.clip_out_of_image()
            xyxy_arr = bbs_keep.to_xyxy_array(dtype=np.float32)
            info['bboxes'] = xyxy_arr.tolist()
            for k, v in info.items():
                if k != 'bboxes':
                    info[k] = [v[i] for i in valid_mask]
        return img, info

    def _do_albumentations_tfm(self, img, info, tfm):
        import albumentations as A
        if isinstance(tfm, A.Compose):
            tfm = tfm.transforms
        else:
            tfm = [tfm]
        info_fields = [k for k in info.keys() if k != 'bboxes']
        tfm = A.Compose(tfm, bbox_params=A.BboxParams('pascal_voc',
                                                      label_fields=info_fields))
        result = tfm(image=img, **info)
        img = result['image']
        for k, v in result.items():
            if k != 'image':
                info[k] = v

        info['bboxes'] = [list(box) for box in info['bboxes']]
        return img, info

    def to_fiftyone(self, name=None, persistent=False, overwrite=True):
        import fiftyone as fo
        dataset = fo.Dataset(name, persistent=persistent, overwrite=overwrite)
        for img_path, info in zip(self.imgs, self.infos):
            img_shape = get_img_shape(img_path)
            sample = fo.Sample(filepath=img_path)
            sample['tags'] = [info.split_type]
            sample['ground_truth'] = fo.Detections(
                detections=[fo.Detection(label=label, bounding_box=real_to_scale(ltrb_to_ltwh(box), img_shape=img_shape)) for
                            label, box in zip(info['labels'], info['boxes'])])
            dataset.add_sample(sample)
        return dataset

    @classmethod
    def from_fiftyone(cls, dataset):
        imgs = []
        infos = ObjDetectionLabelInfoList([])
        for index, item in enumerate(dataset):
            img_path = item.filepath
            img_shape = get_img_shape(img_path)
            imgs.append(img_path)
            labels = []
            boxes = []
            for detection in item['ground_truth'].detections:
                label = detection.label
                box = detection.bounding_box
                box = scale_to_real(box, img_shape)
                box = ltwh_to_ltrb(box)
                labels.append(label)
                boxes.append(box)
            info = ObjDetectionLabelInfo({'labels': labels, 'boxes': boxes})
            info.image_size = (img_shape[0], img_shape[1])
            for tag in item.tags:
                if tag in ['train', 'val', 'test']:
                    info.split_type = tag
                    break
            infos.append(info)
        dataset = cls(imgs, infos)
        return dataset


class ObjDetectionOrientedDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = ObjDetectionOrientedLabelInfoList(self.infos)

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError


class InstanceSegmDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = InstanceSegmLabelInfoList(self.infos)

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError


class SemanticSegmDataset(BaseDataset):
    def __init__(self, imgs, infos, color_mode=None):
        super().__init__(imgs, infos, color_mode)
        self.infos = SemanticSegmLabelInfoList(self.infos)

    def _do_imgaug_tfm(self, img, info, tfm):
        raise NotImplementedError

    def _do_albumentations_tfm(self, img, info, tfm):
        raise NotImplementedError
