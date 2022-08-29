from pyjvl import *


def test_objdetectionoriented_dataset_from_dltp(dltp_dir):
    dataset = ObjDetectionOrientedDataset.from_dltp(dltp_dir / 'Example_ObjDetection_Oriented_Screws.dltp')

    assert isinstance(dataset.imgs, list)
    assert len(dataset.imgs) == 20

    assert isinstance(dataset.infos, list)
    assert len(dataset.infos) == 20


def test_objdetectionoriented_dataset_to_dltp(data_dir, tmp_path):
    dataset = ObjDetectionOrientedDataset.from_dltp(data_dir / 'projects/Example_ObjDetection_Oriented_Screws.dltp')

    ObjDetectionOrientedDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_ObjDetection_Oriented_Screws_gen.dltp',
        parent_dltp_path=data_dir / 'projects/Example_ObjDetection_Oriented_Screws.dltp')
