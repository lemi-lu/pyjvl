from pyjvl import *


def test_instancesegm_dataset_from_dltp(dltp_dir):
    dataset = InstanceSegmDataset.from_dltp(dltp_dir / 'Example_InstanceSegm_PillBags.dltp')

    assert isinstance(dataset.imgs, list)
    assert len(dataset.imgs) == 10

    assert isinstance(dataset.infos, list)
    assert len(dataset.infos) == 10
    total_labels_num = 0
    for info in dataset.infos:
        total_labels_num += len(info['labels'])
    # 94 instance segmentation boxes are actually annotated
    assert total_labels_num == 94


def test_instancesegm_dataset_to_dltp(data_dir, tmp_path):
    dataset = InstanceSegmDataset.from_dltp(data_dir / 'projects/Example_InstanceSegm_PillBags.dltp')

    # test with the property of parent_dltp_path
    SemanticSegmDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_InstanceSegm_PillBags_gen1.dltp',
        parent_dltp_path=data_dir / 'projects/Example_InstanceSegm_PillBags.dltp',
        image_base_path_mode=1)

    # test without the property of parent_dltp_path
    SemanticSegmDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_InstanceSegm_PillBags_gen2.dltp',
        image_base_path_mode=2)

    SemanticSegmDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_InstanceSegm_PillBags_gen3.dltp',
        image_base_path_mode=3)
