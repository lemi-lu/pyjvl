import numpy as np
from pyjvl.core.integrations.mvtec_dlp.region_blob import obj_from_region_blob, obj_to_region_blob


def test_from_objdetection_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'objdetection.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    assert 'box' in obj
    assert obj['box'] == [228, 176, 349, 299]

def test_from_objdetection_oriented_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'objdetection_oriented.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    assert 'rot_box' in obj
    assert np.isclose(obj['rot_box'], [254.571, 120.126, 191.118, 31.404, -13.6556]).all()


def test_from_objdetection_oriented2_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'objdetection_oriented2.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    assert 'rot_box' in obj
    assert np.isclose(obj['rot_box'], [88.908, 197.105, 252.533, 32.3825, -131.131]).all()


def test_from_instance_segm_undef_poly_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'instance_segm_undef_poly.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    assert 'poly' in obj
    assert len(obj['poly']) == 17
    assert np.isclose(obj['poly'][0], [857.0, 424.0]).all()
    assert np.isclose(obj['poly'][-1], [860.0, 449.0]).all()


def test_from_instance_segm_union_poly_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'instance_segm_union_poly.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    assert 'poly' in obj
    assert len(obj['poly']) == 53
    assert np.isclose(obj['poly'][0], [707.746, 140.575]).all()
    assert np.isclose(obj['poly'][-1], [707.746, 142.697]).all()


def test_from_instance_segm_undef_mask_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'instance_segm_undef_mask.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    assert 'poly' in obj
    assert len(obj['poly']) == 166
    assert np.isclose(obj['poly'][0], [742.0, 263.0]).all()
    assert np.isclose(obj['poly'][-1], [741.0, 264.0]).all()


def test_from_semanic_segm_poly_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'semantic_poly.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    assert 'mask' in obj
    assert len(obj['mask']) == 57
    assert np.isclose(obj['mask'][0], [508, 513, 39]).all()
    assert np.isclose(obj['mask'][-1], [529, 529, 89]).all()


def test_from_semanic_segm_mask_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'semantic_mask.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    assert 'mask' in obj
    assert len(obj['mask']) == 11
    assert np.isclose(obj['mask'][0], [291, 293, 124]).all()
    assert np.isclose(obj['mask'][-1], [290, 293, 134]).all()


def test_to_objdetection_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'objdetection.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    new_blob = obj_to_region_blob(obj)
    assert blob == new_blob


def test_to_objdetection_oriented_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'objdetection_oriented.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    new_blob = obj_to_region_blob(obj)
    assert blob == new_blob


def test_to_instance_segm_poly_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'instance_segm_undef_poly.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    new_blob = obj_to_region_blob(obj)
    new_obj = obj_from_region_blob(new_blob)
    assert blob == new_blob


def test_to_semanic_segm_mask_region_blob(data_dir):
    fpath = data_dir / 'misc' / 'mvtec_dltp_region_blob' / 'semantic_mask.bin'
    blob = open(fpath, 'rb').read()
    obj = obj_from_region_blob(blob)
    new_blob = obj_to_region_blob(obj)
    assert blob == new_blob
