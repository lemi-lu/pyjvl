from pyjvl import *


def test_anomaly_dataset_from_dltp(dltp_dir):
    dataset = AnomalyDataset.from_dltp(dltp_dir / 'Example_AnomalyDet_JuiceBottle.dltp')

    assert isinstance(dataset.imgs, list)
    assert len(dataset.imgs) == 390

    assert isinstance(dataset.infos, list)
    assert len(dataset.infos) == 390

    total_labels_nums = 0
    for info in dataset.infos:
        if info['labels'] == ['bad']:
            total_labels_nums += 1

    assert total_labels_nums == 140
