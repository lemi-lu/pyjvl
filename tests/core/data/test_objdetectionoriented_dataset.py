from pyjvl import *


def test_objdetectionoriented_dataset_from_dltp(dltp_dir):
    dataset = ObjDetectionOrientedDataset.from_dltp(dltp_dir / 'Example_ObjDetection_Oriented_Screws.dltp')

    assert isinstance(dataset.imgs, list)
    assert len(dataset.imgs) == 20

    assert isinstance(dataset.infos, list)
    assert len(dataset.infos) == 20
    total_labels_num = 0
    for info in dataset.infos:
        total_labels_num += len(info['labels'])
    # 313 object detection boxes are actually annotated
    assert total_labels_num == 313


def test_objdetectionoriented_dataset_to_dltp(data_dir, tmp_path):
    dataset = ObjDetectionOrientedDataset.from_dltp(data_dir / 'projects/Example_ObjDetection_Oriented_Screws.dltp')

    # test with the property of parent_dltp_path
    ObjDetectionOrientedDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_ObjDetection_Oriented_Screws_gen1.dltp',
        parent_dltp_path=data_dir / 'projects/Example_ObjDetection_Oriented_Screws.dltp',
        image_base_path_mode=1)

    # test without the property of parent_dltp_path
    ObjDetectionOrientedDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_ObjDetection_Oriented_Screws_gen2.dltp',
        image_base_path_mode=2)

    ObjDetectionOrientedDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_ObjDetection_Oriented_Screws_gen3.dltp',
        image_base_path_mode=3)

    # Tests the new split_type attribute function
    # new_path = tmp_path / 'Example_ObjDetection_Oriented_Screws_gen4.dltp'
    # ObjDetectionOrientedDataset(dataset.imgs, dataset.infos).to_dltp(new_path)
    # new_dataset = ObjDetectionOrientedDataset.from_dltp(new_path)
    # assert dataset.infos[0].split_type == new_dataset.infos[0].split_type
    # assert dataset.infos[-1].split_type == new_dataset.infos[-1].split_type
