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


def test_objdetectionoriented_dataset_to_dltp(data_dir):
    dataset = ObjDetectionOrientedDataset.from_dltp(data_dir / 'projects/Example_ObjDetection_Oriented_Screws.dltp')

    # test with the property of parent_dltp_path
    gen_path1 = data_dir / 'Example_ObjDetection_Oriented_Screws_gen1.dltp'
    dataset.to_dltp(
        path=gen_path1,
        parent_dltp_path=data_dir / 'projects/Example_ObjDetection_Oriented_Screws.dltp',
        image_base_path_mode=1)
    os.remove(gen_path1)

    # test without the property of parent_dltp_path
    gen_path2 = data_dir / 'Example_ObjDetection_Oriented_Screws_gen2.dltp'
    dataset.to_dltp(
        path=gen_path2,
        image_base_path_mode=2)
    os.remove(gen_path2)

    gen_path3 = data_dir / 'Example_ObjDetection_Oriented_Screws_gen3.dltp'
    dataset.to_dltp(
        path=gen_path3,
        image_base_path_mode=3)
    os.remove(gen_path3)

    # Tests the new split_type attribute function
    gen_path4 = data_dir / 'Example_ObjDetection_Oriented_Screws_gen4.dltp'
    dataset.to_dltp(gen_path4)
    new_dataset = ObjDetectionOrientedDataset.from_dltp(gen_path4)
    assert dataset.infos[0].split_type == new_dataset.infos[0].split_type
    assert dataset.infos[-1].split_type == new_dataset.infos[-1].split_type
    os.remove(gen_path4)
