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

def test_anomaly_dataset_to_dltp(data_dir):
    dataset = AnomalyDataset.from_dltp(data_dir / 'projects/Example_AnomalyDet_JuiceBottle.dltp')

    # test with the property of parent_dltp_path
    gen_path1 = data_dir / 'Example_AnomalyDet_JuiceBottle_gen1.dltp'
    dataset.to_dltp(
        path=gen_path1,
        image_base_path_mode=1)
    os.remove(gen_path1)

    # test without the property of parent_dltp_path
    gen_path2 = data_dir / 'Example_AnomalyDet_JuiceBottle_gen2.dltp'
    dataset.to_dltp(
        path=gen_path2,
        image_base_path_mode=2)
    os.remove(gen_path2)

    gen_path3 = data_dir / 'Example_AnomalyDet_JuiceBottle_gen3.dltp'
    dataset.to_dltp(
        path=gen_path3,
        image_base_path_mode=3)
    os.remove(gen_path3)
