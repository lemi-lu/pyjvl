import os.path

import copy
import pytest
from pathlib import Path
import torch
import imgaug.augmenters as iaa
import albumentations as A
from pyjvl import *


def test_classification_dataset_init(data_dir):
    pass


def test_classification_dataset_color_mode(data_dir):
    pass


def test_classification_dataset_random_split(data_dir):
    pass


def test_classification_dataset_split_by_func(data_dir):
    pass


def test_classification_dataset_getitem(data_dir):
    pass


def test_classification_dataset_labelset(data_dir):
    pass


def test_classification_dataset_filter_by_func(data_dir):
    pass


def test_classification_dataset_find_dixs(data_dir):
    pass


def test_classification_dataset_filter_by_idxs(data_dir):
    pass


def test_classification_dataset_sorted(data_dir):
    pass


def test_classification_dataset_from_folders(data_dir):
    print('data path:', data_dir)

    assert isinstance(data_dir, Path)


def test_classification_dataset_info_from_func(data_dir):
    pass


def test_classification_dataset_from_dltp(dltp_dir):
    dataset = ClassificationDataset.from_dltp(dltp_dir / 'Example_Classification_Fruit.dltp')

    assert isinstance(dataset.imgs, list)
    assert len(dataset.imgs) == 50
    assert os.path.basename(dataset.imgs[0]) == 'apple_braeburn_001.png'

    assert isinstance(dataset.infos, list)
    # There are actually 50 label messages
    assert len(dataset.infos) == 50
    assert dataset.infos[0]['labels'] == ['apple_braeburn']
    assert dataset.infos[10]['labels'] == ['apple_golden_delicious']
    assert dataset.infos[20]['labels'] == ['apple_topaz']
    assert dataset.infos[0].split_type == 'val'
    assert dataset.infos[1].split_type == 'test'
    assert dataset.infos[2].split_type == 'train'


def test_classification_dataset_to_dltp(data_dir, tmp_path):
    dataset = ClassificationDataset.from_dltp(data_dir / 'projects/Example_Classification_Fruit.dltp')

    # test with the property of parent_dltp_path
    ClassificationDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_Classification_Fruit_gen1.dltp',
        parent_dltp_path=data_dir / 'projects/Example_Classification_Fruit.dltp',
        image_base_path_mode=1)

    # test without the property of parent_dltp_path
    ClassificationDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_Classification_Fruit_gen2.dltp',
        image_base_path_mode=2)

    ClassificationDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_Classification_Fruit_gen3.dltp',
        image_base_path_mode=3)

    # Tests the new split_type attribute function
    new_path = tmp_path / 'Example_Classification_Fruit_gen4.dltp'
    ClassificationDataset(dataset.imgs, dataset.infos).to_dltp(new_path)
    new_dataset = ClassificationDataset.from_dltp(new_path)
    assert dataset.infos[0].split_type == new_dataset.infos[0].split_type
    assert dataset.infos[-1].split_type == new_dataset.infos[-1].split_type


def test_classification_dataset_numpy_tfms(imgs_dir):
    data = ClassificationDataset.from_folders(imgs_dir / 'fruit')
    data.set_numpy_tfms(iaa.Resize(0.5))
    sample = data[0]
    assert sample['img'].shape == torch.Size((3, 150, 200))

    data.set_numpy_tfms(A.Resize(256, 256))
    sample = data[0]
    assert sample['img'].shape == torch.Size((3, 256, 256))


def test_classification_dataset_numpy_tfms_with_predict_infos(imgs_dir):
    data = ClassificationDataset.from_folders(imgs_dir / 'fruit')
    data.predict_infos = copy.deepcopy(data.infos)
    for info in data.predict_infos:
        _len = len(info['labels'])
        info['scores'] = [np.random.rand() for _ in range(_len)]
        info['labels'] = [np.random.choice(data.labelset()[1:]) for _ in range(_len)]

    data.set_numpy_tfms(iaa.Resize(0.5))
    sample = data[0]
    assert sample['img'].shape == torch.Size((3, 150, 200))
    assert sample['predict_info'] is not None

    data.set_numpy_tfms(A.Resize(256, 256))
    sample = data[0]
    assert sample['img'].shape == torch.Size((3, 256, 256))
    assert sample['predict_info'] is not None


def test_classification_dataset_tensor_tfms(data_dir):
    pass


def test_classification_dataset_norm_case(imgs_dir):
    data = ClassificationDataset.from_folders(imgs_dir / 'fruit')
    assert len(data) == 50

    labelset = data.labelset()
    assert len(labelset) == 5

    simple = data[0]

    assert isinstance(simple, dict)
    assert simple['img'].shape == torch.Size((3, 300, 400))

    assert isinstance(simple['info'], dict)
    assert 'labels' in simple['info']

    dm = data.to_data_module(bs=4, num_workers=0)

    loader = dm.train_dataloader()

    img_batch, info_batch = next(iter(loader))
    assert img_batch.shape == torch.Size((4, 3, 300, 400))
