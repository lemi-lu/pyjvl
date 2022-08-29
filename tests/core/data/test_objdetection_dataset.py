from pyjvl import *
import os


def test_objdetection_dataset_from_dltp(dltp_dir):
    dataset = ObjDetectionDataset.from_dltp(dltp_dir / 'Example_ObjDetection_PillBags.dltp')

    assert isinstance(dataset.imgs, list)
    assert len(dataset.imgs) == 10
    assert os.path.basename(dataset.imgs[0]) == 'pill_bag_001.png'

    assert isinstance(dataset.infos, list)
    assert len(dataset.infos) == 10
    assert dataset.infos[0]['labels'][0] == 'Vitamin-B'
    assert dataset.infos[0]['boxes'][0] == [317.0, 402.0, 487.0, 584.0]


def test_objdetection_dataset_to_dltp(data_dir, tmp_path):
    dataset = ObjDetectionDataset.from_dltp(data_dir / 'projects/Example_ObjDetection_PillBags.dltp')

    ObjDetectionDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_ObjDetection_PillBags_gen.dltp',
        parent_dltp_path=data_dir / 'projects/Example_ObjDetection_PillBags.dltp')
