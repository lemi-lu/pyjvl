'''
Copyright (C) 2022 JABIL

'''
from copy import deepcopy
from ..utilities import *
from .label_info import *
from ..evaluation import *
from ..integrations import *
from .dataset_conversion import DatasetConversion

__all__ = ['ClassificationDataset', 'ObjDetectionDataset',
           'ObjDetectionOrientedDataset', 'InstanceSegmDataset',
           'SemanticSegmDataset', 'AnomalyDataset']


def infos_score_to_xy_dot(infos):
    def _item_tfm(item):
        score = item['score']
        l,t,r,b = np.int0(item['box'])
        x = (l+r) // 2
        y = (t+b) // 2
        hw = int((r-l)/2)
        hh = int((b-t)/2)
        if score is not None:
            item['label'] += ":PRED"
            if score == 1.0:
                score = 0.99
            x = x + score
        l = x - hw
        r = x + hw
        t = y - hh
        b = y + hh
        item['score'] = None
        item['box'] = [l,t,r,b]
        return item
    return infos.tfm(_item_tfm)


class BaseDataset:
    '''
    Base Dataset management class for all task types.
    (classification, obj_detection, obj_detection_oriented,
    instance_segmentation, semantic_segmentation).
    '''
    info_class = BaseLabelInfo
    infos_class = BaseLabelInfoList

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
        self.infos = self.infos_class(infos)

        self.color_mode = color_mode

        if len(self.infos) > 0 and self.infos[0].image_size == (0, 0):
            self.update_infos_image_size()

        self.train_numpy_tfms = list()
        self.val_numpy_tfms = list()

        self.train_tensor_tfms = list()
        self.val_tensor_tfms = list()

        self.imgs_cache = dict()
        self.enable_imgs_cache = False
        self.cache_size = None

    def enable_cache(self, is_enable=True, cache_size=None):
        '''
        is_enable (bool): enable or disable img cache
                     img cache will clear when disable it
        cache_size (tuple(w, h)): img size for reduce cache memory usage
        '''
        self.enable_imgs_cache = is_enable
        if is_enable is False:
            self.imgs_cache.clear()
        if cache_size != self.cache_size:
            self.imgs_cache.clear()
        self.cache_size = cache_size

    def update_infos_image_size(self):
        def update_image_size(i):
            img = self.imgs[i]
            if hasattr(img, 'shape'):
                self.infos[i].image_size = img.shape
            else:
                self.infos[i].image_size = get_img_shape(img)

        thread_pool(update_image_size, range(len(self)))

    def convert(self, dataset_class, prefix=None):
        '''
        Convert a dataset to another dataset
        dataset_class (Class): Class of Dataset to be converted
        prefix (str): Prefix of labels
        '''
        data_conversion = DatasetConversion(self)
        dataset_type = dataset_class.__name__[:-7]
        new_dataset = data_conversion.to_dataset(dataset_type, prefix=prefix)
        return new_dataset

    def set_color_mode(self, color_mode):
        self.color_mode = color_mode

    def filter_by_fiftyone_selected(self):
        from ..integrations.fiftyone.utils import get_session
        session = get_session()
        if session.view is None:
            raise ValueError("No data is selected, please select data in fiftyone first")
        idx = []
        idx2 = {}
        if self.__class__.__name__ == 'ObjDetectionDataset':
            dataset_type = 'detection'
        elif self.__class__.__name__ in ['ObjDetectionOrientedDataset', 'InstanceSegmDataset']:
            dataset_type = 'polygon'
        else:
            dataset_type = 'other'
        for sample in session.view:
            idx.append(sample.index)
            if dataset_type == 'detection':
                label_index = []
                for detection in sample.ground_truth.detections:
                    label_index.append(detection['index'])
                idx2[sample.index] = label_index
            if dataset_type == 'polygon':
                label_index = []
                for detection in sample.ground_truth.polylines:
                    label_index.append(detection['index'])
                idx2[sample.index] = label_index
        new_dataset = deepcopy(self)
        if dataset_type != 'other':
            for index in idx2.keys():
                for index2 in idx2[index]:
                    new_dataset.infos[index]['labels'][index2] = new_dataset.infos[index]['labels'][index2] + ':error'
        new_dataset = new_dataset.filter_by_idxs(idx)
        return new_dataset

    def update_from_dltp(self, dltp_path):
        clear_dataset = self.from_dltp(dltp_path)
        new_dataset = deepcopy(self)
        new_dataset.update(clear_dataset)
        return new_dataset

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

    def merge(self, other, replace=False):
        """
        Merge other dataset
        Args:
            other: another dataset.
            replace: replace with other info:class:LabelInfo when the img path are same if set true,
                    else concat other info. Default `False`.
        Returns:
            merged dataset
        """
        if len(self) == 0 and len(other) == 0:
            return self
        if len(self) == 0 and len(other) != 0:
            return other
        elif len(self) != 0 and len(other) == 0:
            return self

        sorted_idxs = np.argsort(self.imgs)
        imgs = [self.imgs[idx] for idx in sorted_idxs]
        infos = deepcopy([self.infos[idx] for idx in sorted_idxs])

        sorted_idxs = np.argsort(other.imgs)
        other_imgs = [other.imgs[idx] for idx in sorted_idxs]
        other_infos = deepcopy([other.infos[idx] for idx in sorted_idxs])

        new_imgs = []
        new_infos = []
        i, j = 0, 0
        while i < len(imgs) and j < len(other_imgs):
            if imgs[i] < other_imgs[j]:
                new_imgs.append(imgs[i])
                new_infos.append(infos[i])
                i += 1
            elif imgs[i] > other_imgs[j]:
                new_imgs.append(other_imgs[j])
                new_infos.append(other_infos[j])
                j += 1
            elif imgs[i] == other_imgs[j]:
                new_imgs.append(imgs[i])
                if replace:
                    new_infos.append(other_infos[j])
                else:
                    new_info = infos[i]
                    for key, value in new_info.items():
                        assert key in other_infos[j]
                        new_info[key] += other_infos[j][key]
                    new_infos.append(new_info)
                i += 1
                j += 1
        if i == len(imgs):
            new_imgs += other_imgs[j:]
            new_infos += other_infos[j:]
        else:
            new_imgs += imgs[i:]
            new_infos += infos[i:]
        return self.__class__(new_imgs, new_infos)

    def update(self, other, refresh=False):
        diff_self = set(self.imgs) - set(other.imgs)
        new_imgs = []
        new_infos = []
        for img, info in zip(self.imgs, self.infos):
            if img in diff_self:
                new_imgs.append(img)
                new_infos.append(info)
        for img, info in zip(other.imgs, other.infos):
            if img not in diff_self:
                new_imgs.append(img)
                new_infos.append(info)
        self.imgs = new_imgs
        self.infos = self.infos.__class__(new_infos)
        if get_session_info() != '' and refresh:
            session = get_session()
            session.view = None
            session.dataset = self.to_fiftyone()

    def update_split_from_fiftyone(self):
        session = get_session()
        for sample in session.dataset:
            for tag in sample.tags:
                if tag in ['train', 'test', 'val']:
                    self.infos[sample.index].split_type = tag
                    break

    def __add__(self, other):
        new_imgs = self.imgs + other.imgs
        new_infos = self.infos + other.infos
        return self.__class__(new_imgs, new_infos)

    def __or__(self, other):
        return self.merge(other)

    def __len__(self):
        '''
        return the number of items in this dataset
        '''
        return len(self.imgs)

    def _load_img(self, path):
        if self.enable_imgs_cache:
            if path in self.imgs_cache:
                return self.imgs_cache[path]
            else:
                import cv2
                img = open_img(path, self.color_mode)
                if self.cache_size is not None:
                    img = cv2.resize(img, self.cache_size)
                self.imgs_cache[path] = img
        else:
            img = open_img(path, self.color_mode)
        return img

    def __getitem__(self, idx):
        '''
        a.__getitem__[idx] <==> a[idx]

        return item (dict):
            {'img': img,
             'info': info,
             'index': index,
             'img_path': img_path,
             ...}
        '''
        img = self.imgs[idx]
        if isinstance(img, (str, Path)):
            img = self._load_img(img)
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
        else:
            data.imgs.clear()
            data.infos.clear()
        return data

    def to_sub_dataset(self, subset_folder, roi_dltp, roi_align=None, img_format='png', img_quality=95):
        '''
        subset_folder (str): /path/of/sub_dataset_folder/
                sub_dataset_folder:
                    ├── roi1
                    │   ├── images
                    │   │   ├── a.jpg
                    │   │   └── b.jpb
                    │   └── projects
                    │       └── roi1_classification.dltp
                    └── roi2
                    └── info.json

        roi_dltp (str): roi_dltp path
        roi_align (callable): for get offset and roate angle
        '''

        def _process_one_img(i):
            img_path = self.imgs[i]
            img = open_img(img_path)
            offset = (0, 0, 0) if roi_align is None else roi_align(img)
            all_sub_offset_infos[i] = offset
            for roi_name, roi_rot_box in roi.items():
                roi_rot_box = roi.get(roi_name, offset)
                roi_img = roi.get_roi_img(img, roi_name, offset)
                save_path = subset_folder / roi_name / 'images' / (img_path.stem + f'.{img_format}')
                all_sub_imgs[roi_name][i] = save_path.absolute()
                all_sub_infos[roi_name][i] = self.infos[i].to_sub_info(roi_rot_box)
                save_img(roi_img, save_path, img_quality=img_quality)

        subset_folder = Path(subset_folder)
        roi = ROI.from_dltp(Path(roi_dltp))
        roi_names = list(roi.keys())
        idxs = list(range(len(self)))
        all_sub_imgs = {roi_name: [None for _ in idxs] for roi_name in roi.keys()}
        all_sub_infos = {roi_name: [None for _ in idxs] for roi_name in roi.keys()}
        all_sub_offset_infos = [None for _ in idxs]
        thread_pool(_process_one_img, idxs)
        roi_dict = {'offset': all_sub_offset_infos, 'roi_names': roi_names,
                    'roi_boxes': [roi.get(roi_name) for roi_name in roi_names]}
        roi_dict['imgs'] = [str(img) for img in self.imgs]
        for roi_name in roi.keys():
            sub_data = self.__class__(all_sub_imgs[roi_name], all_sub_infos[roi_name])
            dltp_path = Path(os.path.join(subset_folder, roi_name, 'projects', roi_name + '.dltp'))
            sub_data.to_dltp(dltp_path)
        obj_to_json(roi_dict, subset_folder / 'info.json')

    @classmethod
    def from_sub_dataset(cls, sub_json):
        '''
        get_origin_dataset from subset_dataset json
        '''
        json_path = sub_json
        json_info = obj_from_json(json_path)
        dltp_dict = {}
        img_list_dict = {}
        for roi_name in json_info['roi_names']:
            dltp_dict[roi_name] = cls.from_dltp(
                Path(json_path).parent / roi_name / 'projects' / f'{roi_name}.dltp')
            img_list_dict[roi_name] = [img.stem.split('.')[0] for img in dltp_dict[roi_name].imgs]
        new_imgs = []
        new_infos = []
        roi = ROI(json_info['roi_names'], json_info['roi_boxes'])
        for index1, img in enumerate(json_info['imgs']):
            offset = json_info['offset'][index1]
            master_info = cls.info_class()
            for roi_name in json_info['roi_names']:
                if Path(img).stem in img_list_dict[roi_name]:
                    index2 = img_list_dict[roi_name].index(Path(img).stem)
                    info = dltp_dict[roi_name].infos[index2]
                    roi_rot_box = roi.get(roi_name, offset)
                    master_info = info.to_master_info(roi_rot_box) + master_info
            new_infos.append(master_info)
            new_imgs.append(img)
        new_infos = cls.infos_class(new_infos)
        new_dataset = cls(new_imgs, new_infos)
        return new_dataset

    def clean_predict_infos(self):
        ''' clean predict infos from dataset infos
        '''
        self.infos = self.infos.get_ground_truth_infos()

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

        idxs = sorted(list(range(len(self))), key=_sort_func, reverse=reverse)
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
            imgs = list_imgs(folders, recurse=recurse, followlinks=followlinks)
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

        def remove_miss_and_error(item):
            if item['label'].endswith(':miss'):
                item['label'] = item['label'][:-5]
            if item['label'].endswith(':error'):
                item['label'] = item['label'][:-6]
            return item

        NAME_MATCH = {
            'ANOMALY_DETECTION': 'AnomalyDataset',
            'CLASSIFICATION': 'ClassificationDataset',
            'OBJECT_DETECTION': 'ObjDetectionDataset',
            'OBJECT_DETECTION_RECT2': 'ObjDetectionOrientedDataset',
            'SEMANTIC_SEGMENTATION': 'SemanticSegmDataset',
            'INSTANCE_SEGMENTATION_RECT1': 'InstanceSegmDataset',
        }

        db_data = SqliteDltpParsing(path).obj_from_dltp()
        method = db_data['project']['method'][0]
        if cls.__name__ == 'ClassificationDataset' and (
                NAME_MATCH[method] in ['ClassificationDataset', 'AnomalyDataset']):
            imgs, infos = SqliteDltpParsing(path).to_dataset(db_data)
            new_dataset = cls(imgs, infos)
        elif NAME_MATCH[method] == cls.__name__:
            imgs, infos = SqliteDltpParsing(path).to_dataset(db_data)
            new_dataset = cls(imgs, infos)
        else:
            raise Exception(f'Please use the class: {NAME_MATCH[method]} !!!')
        new_dataset.infos = new_dataset.infos.filter(lambda item: not item['label'].endswith(':over'))
        new_dataset.infos = new_dataset.infos.filter(lambda item: not item['label'].endswith(':PRED'))
        new_dataset.infos = new_dataset.infos.tfm(remove_miss_and_error)

        return new_dataset

    @classmethod
    def from_dltps(cls, path_list):
        ''' import dataset from multi Mvtec deep learning tool project
        path_list (tuple or list): list of dltp_path
        '''
        data = None
        for path in path_list:
            _data = cls.from_dltp(path)
            if data is None:
                data = _data
            else:
                data = data + _data
        return data

    def check_dltp_save_path(self, path, image_base_path_mode=1):
        if not os.path.isabs(path):
            path = os.path.abspath(path)
        if image_base_path_mode not in [1, 2, 3]:
            raise ValueError('Please enter the specified value, Optional:[1,2,3] ')
        else:
            if image_base_path_mode == 1:
                try:
                    imgs_common_path = os.path.commonpath(self.imgs)
                    os.path.commonpath([path, imgs_common_path])
                except ValueError:
                    print("""=======================Warning=======================\n
                    Because imgs_path and save_path don't have the same drive\n
                    This code will change the storage path to absolute path Automatically\n""")
                    image_base_path_mode = 3
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path, image_base_path_mode

    def to_dltp(self, path, parent_dltp_path=None, image_base_path_mode=1, anomaly=False, with_pred=False):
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
             :param anomaly: bool
             :param with_pred: bool. False(default); if True, save with predicted result.
                label will be added ":PRED". ['apple'] -> ['apple:PRED']
        """
        from ..integrations.mvtec_dlp.utils import SqliteDltpGenerator

        path, image_base_path_mode = self.check_dltp_save_path(path, image_base_path_mode)
        if not with_pred:
            infos = self.infos.get_ground_truth_infos()
        else:
            infos = self.infos.tfm(tfm_pred_label)
        SqliteDltpGenerator(parent_dltp_path, self.imgs, infos).save(path, image_base_path_mode, anomaly=anomaly)

    def to_data_module(self, bs=8, num_workers=4, train_batch_sampler='balance',
                       train_batch_tfm=None, val_batch_tfm=None, num_background=None, **kwargs):
        '''
        convert to pytorch_lightning.LightningDataModule
        Args:
            bs (int): batch_size
            num_workers (int): workers number
            batch_sampler (Optional[str]): one of [None, 'balance']
            train_batch_tfm:
            val_batch_tfm:
            num_background (int): how many background images included in one batch.
                If set None, the background images will be sampled as a category.
                Default: None.
        '''
        from .data_module import DefaultDataModule
        return DefaultDataModule(self, bs=bs, num_workers=num_workers,
                                 train_batch_sampler=train_batch_sampler,
                                 train_batch_tfm=train_batch_tfm, val_batch_tfm=val_batch_tfm,
                                 num_background=num_background, **kwargs)

    def set_numpy_tfms(self, train_tfms, val_tfms='same_as_train'):
        '''
        set tfms for numpy format

        tfms can be single tfm or list of tfm.

        supported tfm format:
            - callable: custom img and info transform
                    eg:  def resize(item):
                            item['img'] = cv2.resize(item['img'], (256, 256))
                            # item['info'] = resize_info_by_your_self(item['info'])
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
        img_shape = item['img'].shape
        tfm = tfm.to_deterministic()
        item['img'] = tfm.augment_images([item['img']])[0]
        item['info'] = item['info'].do_imgaug_tfm(tfm, img_shape, item['img'].shape)
        return item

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
            elif hasattr(tfm, '__call__'):
                item = tfm(item)
        return item

    def _to_tensor(self, item):
        ''' convert numpy format to torch.Tensor format
        '''
        from torchvision.transforms.functional import to_tensor
        item['img'] = to_tensor(item['img'].copy())
        c, h, w = item['img'].shape
        item['info'] = item['info'].to_tensor(w, h)
        return item

    def _do_tensor_tfms(self, item):
        info = item['info']
        tfms = self.train_tensor_tfms if info.split_type == 'train' else self.val_tensor_tfms
        for tfm in tfms:
            item = tfm(item)
        return item

    def sanity_check(self):
        if not len(self.infos) == len(self.imgs):
            Exception('The number of images and those of labels are inconsistent. Please check the dataset')
        assert self.color_mode in [None, 'L', 'RGB']
        # check whether the image path exists
        if self.imgs and isinstance(self.imgs[0], (str, Path)):
            for filepath in tqdm(self.imgs, desc='check img_path'):
                if not os.path.exists(filepath):
                    Exception("not exist {filepath}, please check your dataset carefully")
        self.infos.sanity_check()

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
        dataset name start with temp_ and add the current date and time
        '''
        from datetime import datetime
        import fiftyone as fo

        now_time = datetime.now()
        if name is None:
            name = 'temp_' + now_time.strftime('%y.%m.%d.%H.%M.%S.%f')
            if len(name) > 29:
                name = name[:29]
        dataset = fo.Dataset(name, persistent=persistent, overwrite=overwrite)

        samples = []
        for dataset_name in fo.list_datasets():
            if dataset_name.startswith('temp_') and len(dataset_name) > 29:
                dataset_name = dataset_name[:29]
            if dataset_name.startswith('temp_') and (now_time - datetime.strptime(dataset_name[5:],
                                                                                  '%y.%m.%d.%H.%M.%S.%f')).total_seconds() >= 3600 * 24:
                fo.delete_dataset(dataset_name)

        dataset_info = self.dataset_info()
        for index, (img_path, info) in enumerate(zip(self.imgs, self.infos)):
            sample = info.to_sample(img_path, dataset_info)
            sample['index'] = index
            samples.append(sample)

        dataset.add_samples(samples)
        dataset.classes = {'ground_truth': self.labelset(), 'predictions': self.labelset()}
        return dataset

    def show(self, name=None, in_jupyter=False, show_chart=False, compute_matedata=False):
        '''
        Displays A fiftyone dataset,
        which is displayed in jupyter if the in_jupyter is True
        otherwise A link will display that you can open in your browser
        if split_label: The label axis will distinguish between prediction and ground truth
        '''
        from IPython.display import display
        fiftyone_dataset = self.to_fiftyone(name=name)
        if compute_matedata:
            fiftyone_dataset.compute_metadata()
        show_fiftyone_dataset(fiftyone_dataset, in_jupyter)
        if len(self.infos) == 0:
            raise ValueError('The data set is empty!')
        if show_chart:
            self.show_interactive_chart()

    def show_interactive_chart(self):
        from IPython.display import display
        pdata = self.infos.to_dataframe()
        labelset = pdata['label'].unique().tolist()
        plot = get_interactive_tab(labelset, pdata, self.infos[0].image_size)
        display(plot)

    def get_dist(self, sub_func=None, with_pred=False):
        '''
        param: see self.show_dist(self, sub_func=None, with_pred=Fals)
        '''
        dist = {}
        id_sub_dict = {}
        if sub_func is None:
            sub_set = ["train", "val", "test"]
            id_sub_dict = {i: self.infos[i].split_type for i in range(len(self))}
        else:
            def get_sub(i):
                id_sub_dict[i] = str(sub_func(self._get_base_item(i)))
            thread_pool(get_sub, list(range(len(self))))
            sub_set = sorted(list(set(id_sub_dict.values())))

        for i in range(len(self)):
            info = self.infos[i]
            if with_pred:
                info = info.tfm(tfm_pred_label)
                labels = info['labels']
            else:
                labels = info.get_ground_truth_info()['labels']
            if not labels:
                labels = ['background']
            for label in labels:
                if label not in dist.keys():
                    # dist[label] = {'train': 0, 'val': 0, 'test': 0}
                    dist[label] = {sub: 0 for sub in sub_set}
                dist[label][id_sub_dict[i]] += 1
        return dist

    def _show_dist(self, data):
        '''
        data: dict
        '''
        import plotly.express as px
        import pandas as pd
        data = pd.DataFrame(data).T
        ys = data.columns
        data['labels'] = data.index
        data['total_count'] = sum([data[k] for k in ys])
        data = data.sort_values('total_count', ascending=False)
        fig = px.bar(data, x="labels", y=ys)
        fig.show()

    def show_dist(self, sub_func=None, with_pred=False):
        '''
        :param with_pred: bool.
            False(default): only show GroundTruth distribution (info['score'] is None.)
            True: only show predicted distribution with ":PRED". ['GT'] -> ['GT:PRED'] (info['score'] is not None.)
                - eg: classes: 'apple', 'pear' -> 'apple', 'pear', 'apple:PRED', 'prer:PRED'
        sub_func: func(item)
            eg 1: lambda item: get_img_shape(item['img_path])
            eg 2:
                def get_img_type(item):
                    osp.basename(str(item['img_path']))[-4:]
        '''
        dist_dict = self.get_dist(sub_func, with_pred)
        self._show_dist(dist_dict)
        # self.infos.show_dist(with_pred)

    def vis(self, idxs=None, ncols=5, nrows=1, size=320, sync_axes=False,
            selected_transform='With Transform'):
        '''
        idxs (list of index): [1, 2, 5, ..]
        ncols (int): number of image cols
        nrows (int): number of image rows
        size (int): default image widget size
        sync_axes (bool): sync all image widget x/y axes
        selected_transform (str): one of ['With Transform',
                                          'Without Transform',
                                          'Debug Transform']
        '''
        from .vis import DatasetVis
        return DatasetVis(self, idxs=idxs, ncols=ncols, nrows=nrows,
                          size=size, sync_axes=sync_axes, selected_transform=selected_transform)


class ClassificationDataset(BaseDataset):
    '''
    Classification Dataset management class

    eg:
        data = ClassificationDataset.from_dltp('/path/of/classification_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = ClassificationLabelInfo
    infos_class = ClassificationLabelInfoList

    def balanced_class_weights(self):
        """
        Compute the balanced class weights
        Returns (Dict):
            balanced class weights corresponding to `ds.labelset()`
        """
        dist = self.infos.get_dist()
        labels = self.labelset()
        total_size = sum(dist.values())
        avg_weight = 1. / len(labels)
        bcw = {}
        for label in labels:
            count = dist[label]
            bcw[label] = avg_weight * total_size / count
        return bcw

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

    def to_dltp(self, path, parent_dltp_path=None, image_base_path_mode=1, anomaly=False, with_pred=False):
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
             :param anomaly: bool
             :param with_pred: bool. False(default); no use yet.
        """
        from ..integrations.mvtec_dlp.utils import SqliteDltpGenerator

        path, image_base_path_mode = self.check_dltp_save_path(path, image_base_path_mode)
        infos = self.infos.get_ground_truth_infos()
        if False:
            if not with_pred:
                infos = self.infos.get_ground_truth_infos()
            else: # with_pred
                assert len(self.infos[0]['scores']) <= 2
                if len(self.infos[0]['scores']) == 2:
                    infos = ClassificationLabelInfoList([])
                    for info in self.infos:
                        for i, s in enumerate(info['scores']):
                            if s is None:
                                label_merged =  info['labels'][i] + " :" + info['labels'][(i+1) % 2]
                                infos.append(ClassificationLabelInfo({'labels': [label_merged], 'scores': [None]}))
                                break
                elif len(self.infos[0]['scores']) == 1: # when predict no-label dataset
                    def _tfm_score(item):
                        item['score'] = None
                        item['label'] += ":PRED"
                        return item
                    infos = self.infos.tfm(_tfm_score)
                else:
                    infos = self.infos.get_ground_truth_infos()
        SqliteDltpGenerator(parent_dltp_path, self.imgs, infos).save(path, image_base_path_mode, anomaly=anomaly)

    def _do_albumentations_tfm(self, item, tfm):
        item['img'] = tfm(image=item['img'])['image']
        return item

    def eval(self, show=True, show_chart=False, compute_matedata=False, name=None, in_jupyter=None):
        if self.dataset_info().multi_label:
            return MultiClassificationEval(self, show=show, show_chart=show_chart, compute_matedata=compute_matedata,
                                           name=name, in_jupyter=in_jupyter)
        else:
            return SingleClassificationEval(self, show=show, show_chart=show_chart, compute_matedata=compute_matedata,
                                            name=name, in_jupyter=in_jupyter)


class ObjDetectionDataset(BaseDataset):
    '''
    ObjDetection Dataset management class

    eg:
        data = ObjDetectionDataset.from_dltp('/path/of/ObjDetection_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = ObjDetectionLabelInfo
    infos_class = ObjDetectionLabelInfoList

    def _do_albumentations_tfm(self, item, tfm):
        import albumentations as A
        if isinstance(tfm, A.Compose):
            tfm = tfm.transforms
        else:
            tfm = [tfm]

        info = item['info']

        info_fields = [k for k in info.keys() if k != 'boxes']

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

        item['info'] = info
        return item

    def to_dltp(self, path, parent_dltp_path=None, image_base_path_mode=1, anomaly=False, with_pred=False):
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
             :param anomaly: bool
             :param with_pred: bool. False(default); if True, save with predicted result.
                label will be added ":PRED". ['GT'] -> ['GT:PRED']
        """
        from ..integrations.mvtec_dlp.utils import SqliteDltpGenerator

        path, image_base_path_mode = self.check_dltp_save_path(path, image_base_path_mode)
        if not with_pred:
            infos = self.infos.get_ground_truth_infos()
        else: # with_pred
            infos = infos_score_to_xy_dot(self.infos)
        SqliteDltpGenerator(parent_dltp_path, self.imgs, infos).save(path, image_base_path_mode, anomaly=anomaly)

    def eval(self, show=True, show_chart=False, compute_matedata=False, name=None, in_jupyter=None):
        return ObjDetectionEval(self, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name,
                                in_jupyter=in_jupyter)


class ObjDetectionOrientedDataset(BaseDataset):
    '''
    ObjDetectionOriented Dataset management class

    eg:
        data = ObjDetectionOrientedDataset.from_dltp('/path/of/ObjDetectionOriented_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = ObjDetectionOrientedLabelInfo
    infos_class = ObjDetectionOrientedLabelInfoList

    def _do_albumentations_tfm(self, item, tfm):
        import albumentations as A
        if isinstance(tfm, A.Compose):
            tfm = tfm.transforms
        else:
            tfm = [tfm]

        info = item['info']

        # do tfm
        keypoints = rot_boxes_to_kps(info['rot_boxes'])
        tfm = A.Compose(tfm, keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
        result = tfm(image=item['img'], keypoints=keypoints)
        kpoint = result['keypoints']
        rot_boxes = kps_to_rot_boxes(kpoint, result['image'].shape)
        new_labels = []
        new_rot_boxes = []
        for rot_box, label in zip(rot_boxes, info['labels']):
            if rot_box is not None:
                new_rot_boxes.append(rot_box)
                new_labels.append(label)
        info['rot_boxes'] = new_rot_boxes
        info['labels'] = new_labels
        item['img'] = result['image']
        item['info'] = info
        return item

    def eval(self, show=True, show_chart=False, compute_matedata=False, name=None, in_jupyter=None):
        return ObjDetectionOrientedEval(self, show=show, show_chart=show_chart, compute_matedata=compute_matedata,
                                        name=name, in_jupyter=in_jupyter)


class InstanceSegmDataset(BaseDataset):
    '''
    InstanceSegmentation Dataset management class

    eg:
        data = InstanceSegmDataset.from_dltp('/path/of/instancesegm_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = InstanceSegmLabelInfo
    infos_class = InstanceSegmLabelInfoList

    def _do_albumentations_tfm(self, item, tfm):
        raise NotImplementedError

    def eval(self, show=True, show_chart=False, compute_matedata=False, name=None, in_jupyter=None):
        return InstanceSegmEval(self, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name,
                                in_jupyter=in_jupyter)


class SemanticSegmDataset(BaseDataset):
    '''
    SemanticSegmentation Dataset management class

    eg:
        data = SemanticSegmDataset.from_dltp('/path/of/semanticsegm_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = SemanticSegmLabelInfo
    infos_class = SemanticSegmLabelInfoList

    def limit_region(self, width, height):
        for info in self.infos:
            for index in range(len(info['regions'])):
                region = info['regions'][index].copy()
                mask = (region[:, 2] >= 0) & (region[:, 2] <= height)
                region[:, 0] = np.maximum(region[:, 0], 0)
                region[:, 1] = np.minimum(region[:, 1], width)
                region = region[mask]
                info['regions'][index] = region

    def _do_imgaug_tfm(self, item, tfm):
        img_shape = item['img'].shape
        labelset = self.labelset()
        tfm = tfm.to_deterministic()
        item['img'] = tfm.augment_images([item['img']])[0]
        item['info'] = item['info'].do_imgaug_tfm(tfm, img_shape, item['img'].shape, labelset)
        return item

    def _do_albumentations_tfm(self, item, tfm):
        labelset = self.labelset()
        img_h, img_w = item['img'].shape[:2]
        mask = item['info'].to_mask(labelset, (img_h, img_w), offset_predict=True)
        transformed = tfm(image=item['img'], mask=mask)
        item['img'] = transformed['image']
        mask = transformed['mask']
        item['info'] = item['info'].from_mask(mask, labelset)
        return item

    def to_fiftyone(self, name=None, persistent=False, overwrite=True):
        dataset = super().to_fiftyone(name=name, persistent=persistent, overwrite=overwrite)
        mask_targets = {}
        for index, item in enumerate(self.labelset()):
            if index != 0:
                mask_targets[index] = item
        dataset.default_mask_targets = mask_targets
        dataset.save()
        return dataset

    def eval(self, show=True, show_chart=False, compute_matedata=False, name=None, in_jupyter=None):
        return SemanticSegmEval(self, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name,
                                in_jupyter=in_jupyter)


class AnomalyDataset(SemanticSegmDataset):
    '''
    Anomaly Dataset management class

    eg:
        data = AnomalyDataset.from_dltp('/path/of/semanticsegm_dataset.dltp')
        dm = data.to_data_module()
    '''
    info_class = AnomalyLabelInfo
    infos_class = AnomalyLabelInfoList

    @classmethod
    def from_dltp(cls, path):
        ''' import anomaly dataset from Mvtec deep learning tool project
        path (str): path of dltp

        supported dltp project type:
            - CLASSIFICATION:
                - labels:
                    - 'ok', 'good' -> backgroud
                    - others       -> 'bad'
                - regions: full image
            - OBJECT_DETECTION:
                - labels: all to 'bad'
                - regions: box to region
            - OBJECT_DETECTION_RECT2:
                - labels: all to 'bad'
                - regions: rot_box to region
            - SEMANTIC_SEGMENTATION:
                - labels: all to 'bad'
                - regions: not change
            - INSTANCE_SEGMENTATION_RECT1:
                - labels: all to 'bad'
                - regions: polygon to region
        '''
        from ..integrations.mvtec_dlp.utils import SqliteDltpParsing
        db_data = SqliteDltpParsing(path).obj_from_dltp()
        method = db_data['project']['method'][0]
        imgs, infos = SqliteDltpParsing(path).to_dataset(db_data)

        if method == 'ANOMALY_DETECTION':
            infos = ClassificationLabelInfoList(infos)

        def _info_to_anomaly(i):
            infos[i].image_size = get_img_shape(imgs[i])
            infos[i] = infos[i].to_anomaly()

        thread_pool(_info_to_anomaly, range(len(imgs)))

        return cls(imgs, infos)

    def to_classification_dataset(self):
        imgs = self.imgs
        infos = self.infos.to_classification()
        return ClassificationDataset(imgs=imgs, infos=infos)

    def to_semantic_segm_dataset(self):
        return SemanticSegmDataset(imgs=self.imgs, infos=self.infos)

    def to_objdetection_dataset(self, ignore_box=True):
        imgs = self.imgs
        infos = self.infos.to_objdetection(ignore_box=ignore_box)
        return ObjDetectionDataset(imgs=imgs, infos=infos)

    def eval(self, show=True, show_chart=False, compute_matedata=False, name=None, in_jupyter=None):
        return AnomalyEval(self, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name,
                           in_jupyter=in_jupyter)

    def random_split(self, train_pct=0.6, train_only_good=True):
        '''
        The data set will be divided into three parts: train | val
        val_pct is decided by train_pct: val_pct = 1 - train_pct
        train_only_good (bool): is only train good pictures?
        '''
        assert train_pct <= 1.0
        val_pct = 1.0 - train_pct
        self.infos.random_split(train_pct=train_pct, val_pct=val_pct)
        if train_only_good:
            for info in self.infos:
                if info['labels']:
                    info.split_type = 'val'
