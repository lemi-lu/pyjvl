from pyjvl import *


def test_instancesegm_dataset_from_dltp(dltp_dir):
    dataset = InstanceSegmDataset.from_dltp(dltp_dir / 'Example_InstanceSegm_PillBags.dltp')

    assert isinstance(dataset.imgs, list)
    assert len(dataset.imgs) == 10

    assert isinstance(dataset.infos, list)
    assert len(dataset.infos) == 10
    for info in dataset.infos:
        print(len(info['labels']), len(info['polygons']))
        print(info['labels'], len(info['polygons']))


def test_instancesegm_dataset_to_dltp(data_dir, tmp_path):
    dataset = InstanceSegmDataset.from_dltp(data_dir / 'projects/Example_InstanceSegm_PillBags.dltp')

    SemanticSegmDataset(dataset.imgs, dataset.infos).to_dltp(
        path=tmp_path / 'Example_InstanceSegm_PillBags_gen.dltp',
        parent_dltp_path=data_dir / 'projects/Example_InstanceSegm_PillBags.dltp')
