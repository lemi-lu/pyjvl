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
    total_labels_num = 0
    for info in dataset.infos:
        total_labels_num += len(info['labels'])
    # 100 object detection boxes are actually annotated
    assert total_labels_num == 100


def test_objdetection_dataset_to_dltp(data_dir, tmp_path):
    dataset = ObjDetectionDataset.from_dltp(data_dir / 'projects/Example_ObjDetection_PillBags.dltp')

    # test with the property of parent_dltp_path
    ObjDetectionDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_ObjDetection_PillBags_gen1.dltp',
        parent_dltp_path=data_dir / 'projects/Example_ObjDetection_PillBags.dltp',
        image_base_path_mode=1)

    # test without the property of parent_dltp_path
    ObjDetectionDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_ObjDetection_PillBags_gen2.dltp',
        image_base_path_mode=2)

    ObjDetectionDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_ObjDetection_PillBags_gen3.dltp',
        image_base_path_mode=3)

    # Tests the new split_type attribute function
    new_path = tmp_path / 'Example_ObjDetection_PillBags_gen4.dltp'
    ObjDetectionDataset(dataset.imgs, dataset.infos).to_dltp(new_path)
    new_dataset = ObjDetectionDataset.from_dltp(new_path)
    assert dataset.infos[0].split_type == new_dataset.infos[0].split_type
    assert dataset.infos[-1].split_type == new_dataset.infos[-1].split_type
