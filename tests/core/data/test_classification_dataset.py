import pytest
from pathlib import Path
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
    #dataset = ClassificationDataset.from_dltp(dltp_dir / 'data/projects/Example_Classification_Fruit.dltp')
    pass


def test_classification_dataset_to_dltp(data_dir):
    pass


def test_classification_dataset_numpy_tfms(data_dir):
    pass


def test_classification_dataset_tensor_tfms(data_dir):
    pass


def test_classification_dataset_norm_case(imgs_dir):
    dataset = ClassificationDataset.from_folders(imgs_dir / 'fruit')
    assert len(dataset) == 50

    dataset.info_from_folder()

    labelset = dataset.labelset()
    assert len(labelset) == 5
