import copy
import torch
import imgaug.augmenters as iaa
import albumentations as A
from pyjvl import *


def test_semanticsegm_dataset_from_dltp(dltp_dir):
    dataset = SemanticSegmDataset.from_dltp(dltp_dir / 'Example_SemanticSegm_Pills.dltp')

    assert isinstance(dataset.imgs, list)
    assert len(dataset.imgs) == 30

    assert isinstance(dataset.infos, list)
    assert len(dataset.infos) == 30
    total_labels_num = 0
    for info in dataset.infos:
        total_labels_num += len(info['labels'])
    # 26 semantic segmentation boxes are actually annotated
    assert total_labels_num == 26


def test_semanticsegm_dataset_to_dltp(data_dir):
    dataset = SemanticSegmDataset.from_dltp(data_dir / 'projects/Example_SemanticSegm_Pills.dltp')

    # test with the property of parent_dltp_path
    gen_path1 = data_dir / 'Example_SemanticSegm_Pills_gen1.dltp'
    dataset.to_dltp(
        path=gen_path1,
        parent_dltp_path=data_dir / 'projects/Example_SemanticSegm_Pills.dltp',
        image_base_path_mode=1)
    os.remove(gen_path1)

    # test without the property of parent_dltp_path
    gen_path2 = data_dir / 'Example_SemanticSegm_Pills_gen2.dltp'
    dataset.to_dltp(
        path=gen_path2,
        image_base_path_mode=2)
    os.remove(gen_path2)

    gen_path3 = data_dir / 'Example_SemanticSegm_Pills_gen3.dltp'
    dataset.to_dltp(
        path=gen_path3,
        image_base_path_mode=3)
    os.remove(gen_path3)

    # Tests the new split_type attribute function
    gen_path4 = data_dir / 'Example_SemanticSegm_Pills_gen4.dltp'
    SemanticSegmDataset(dataset.imgs, dataset.infos).to_dltp(gen_path4)
    new_dataset = SemanticSegmDataset.from_dltp(gen_path4)
    assert dataset.infos[0].split_type == new_dataset.infos[0].split_type
    assert dataset.infos[-1].split_type == new_dataset.infos[-1].split_type
    os.remove(gen_path4)


def test_semanticsegm_dataset_numpy_tfms(data_dir):
    data = SemanticSegmDataset.from_dltp(data_dir / 'projects/Example_SemanticSegm_Pills.dltp')
    data.set_numpy_tfms(iaa.Resize(0.5))
    sample = data[0]
    assert sample['img'].shape == torch.Size((3, 150, 316))
    xsxey = sample['info']['regions'][0][0]
    assert np.isclose(xsxey, [146, 146, 62]).all()

    data.set_numpy_tfms(A.Resize(256, 256))
    sample = data[0]
    assert sample['img'].shape == torch.Size((3, 256, 256))
    xsxey = sample['info']['regions'][0][0]
    assert np.isclose(xsxey, [118, 119, 106]).all()
