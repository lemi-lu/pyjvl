from pyjvl import *


def test_semanticsegm_dataset_from_dltp(dltp_dir):
    dataset = SemanticSegmDataset.from_dltp(dltp_dir / 'Example_SemanticSegm_Pills.dltp')

    assert isinstance(dataset.imgs, list)
    assert len(dataset.imgs) == 30

    assert isinstance(dataset.infos, list)
    assert len(dataset.infos) == 30


def test_semanticsegm_dataset_to_dltp(data_dir):
    dataset = SemanticSegmDataset.from_dltp(data_dir / 'projects/Example_SemanticSegm_Pills.dltp')

    SemanticSegmDataset(dataset.imgs, dataset.infos).to_dltp(
        path=data_dir / 'Example_SemanticSegm_Pills_gen.dltp',
        parent_dltp_path=data_dir / 'projects/Example_SemanticSegm_Pills.dltp')

