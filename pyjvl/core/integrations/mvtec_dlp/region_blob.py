'''
Copyright (C) 2022 JABIL

'''
import numpy as np
from ...utilities.region import (polygon_to_mask, mask_to_polygon,
                                 mask_to_rle, rle_to_mask, polygon_to_bbox)


class RegionType:
    DetRegion = 1
    SegRegion = 3


def _read_nums(blob, dtype, num=1):
    dt = np.dtype(dtype).newbyteorder('>')
    length = int(num * dt.itemsize)
    num_arr = np.frombuffer(blob[: length], dtype=dt)
    if num == 1:
        num_arr = num_arr[0]
    return num_arr, blob[length:]


def _write_nums(blob, nums, dtype):
    dt = np.dtype(dtype).newbyteorder('>')
    num_arr = np.asarray(nums, dt)
    blob += num_arr.tobytes()
    return blob


def _read_str(blob):
    num, blob = _read_nums(blob, np.uint32)
    ret_str, blob = _read_nums(blob, np.uint16, num / 2)
    ret_str = ret_str.astype(np.uint8).tobytes()
    return ret_str, blob


def _write_str(blob, bstr):
    blob = _write_nums(blob, len(bstr) * 2, np.uint32)
    arr = np.frombuffer(bstr, dtype=np.uint8)
    blob += arr.astype('>u2').tobytes()
    return blob


def obj_from_region_blob(blob, ins_seg=False):
    '''
    in: blob (bytes):

    out:
        ObjDetection: {'box': [l, t, r, b]}
        ObjDetectionOriented: {'rot_box': [x, y, w, h, r]}
        SemanticSegm: {'mask': [[xs,xe,y], [xs,xe,y], ...]}
        InstanceSegm: {'poly': [[x,y], [x,y], ...]}
    '''
    region_type, blob = _read_nums(blob, np.uint8)
    if region_type == RegionType.DetRegion:
        box_blob_length = 4 * 8
        rot_box_blob_length = 5 * 8
        # objdetection
        if len(blob) == box_blob_length:
            xyxy, _ = _read_nums(blob, np.float64, 4)
            return {'box': xyxy.tolist()}
        # objdetection_oriented
        if len(blob) == rot_box_blob_length:
            xywhr, _ = _read_nums(blob, np.float64, 5)
            xywhr = xywhr.tolist()
            xywhr[-1] = -np.rad2deg(xywhr[-1])
            return {'rot_box': xywhr}
    elif region_type == RegionType.SegRegion:
        seg_type, blob = _read_str(blob)
        if ins_seg:
            # instance segmentation
            if seg_type == b'OP':
                _, blob = _read_nums(blob, np.uint64)  # object num
                _, blob = _read_str(blob)  # 'UNDEF', 'UNION', ...
                instance_type, blob = _read_str(blob)  # 'MASK', 'POLY'
                if instance_type == b'MASK':
                    num, blob = _read_nums(blob, np.uint64)
                    rle_arr, blob = _read_nums(blob, np.int64, num * 3)
                    rle_arr = rle_arr.reshape(-1, 3)
                    mask = rle_to_mask(rle_arr)
                    xy_arr = mask_to_polygon(mask)
                    return {'poly': xy_arr}

                if instance_type == b'POLY':
                    num, blob = _read_nums(blob, np.uint64)
                    xy_arr, blob = _read_nums(blob, np.float64, num * 2)
                    xy_arr = xy_arr.reshape(-1, 2)
                    return {'poly': xy_arr}

            elif seg_type == b'MASK':
                num, blob = _read_nums(blob, np.uint64)
                rle_arr, blob = _read_nums(blob, np.int64, num * 3)
                rle_arr = rle_arr.reshape(-1, 3)
                mask = rle_to_mask(rle_arr)
                xy_arr = mask_to_polygon(mask)
                return {'poly': xy_arr}

            elif seg_type == b'POLY':
                num, blob = _read_nums(blob, np.uint64)
                xy_arr, blob = _read_nums(blob, np.float64, num * 2)
                xy_arr = xy_arr.reshape(-1, 2)
                return {'poly': xy_arr}
        else:
            # semantic segmentation
            if seg_type == b'MASK':
                num, blob = _read_nums(blob, np.uint64)
                rle_arr, blob = _read_nums(blob, np.int64, num * 3)
                rle_arr = rle_arr.reshape(-1, 3)
                return {'mask': rle_arr}

            elif seg_type == b'POLY':
                num, blob = _read_nums(blob, np.uint64)
                xy_arr, blob = _read_nums(blob, np.float64, num * 2)
                xy_arr = xy_arr.reshape(-1, 2)
                mask = polygon_to_mask(xy_arr)
                rle_arr = mask_to_rle(mask)
                return {'mask': rle_arr}

            # objdetection_oriented
            elif seg_type == b'RECT2':
                xywhr, _ = _read_nums(blob, np.float64, 5)
                xywhr = xywhr.tolist()
                xywhr[-1] = -np.rad2deg(xywhr[-1])
                return {'rot_box': xywhr}
            
            elif seg_type == b'RECT1':
                xywh, _ = _read_nums(blob, np.float64, 4)
                x, y, w, h = xywh.tolist()
                xyxy = [x, y, x + w, y + h]
                return {'box': xyxy}

    raise NotImplementedError


def obj_to_region_blob(obj):
    '''
    in:
        obj (dict):
            ObjDetection: {'box': [l, t, r, b]}
            ObjDetectionOriented: {'rot_box': [x, y, w, h, r]}
            SemanticSegm: {'mask': [[xs,xe,y], [xs,xe,y], ...]}
            InstanceSegm: {'poly': [[x,y], [x,y], ...]}
    out:
        blob (bytearray)
    '''
    blob = bytearray()
    if 'box' in obj or 'rot_box' in obj:
        blob = _write_nums(blob, RegionType.DetRegion, np.uint8)
        # objdetection
        if 'box' in obj:
            return _write_nums(blob, obj['box'], np.float64)
        # objdetection_oriented
        if 'rot_box' in obj:
            xywhr = obj['rot_box'].copy()
            xywhr[-1] = - np.deg2rad(xywhr[-1])
            return _write_nums(blob, xywhr, np.float64)
    else:
        blob = _write_nums(blob, RegionType.SegRegion, np.uint8)
        # instance segmentation
        if 'poly' in obj:
            blob = _write_str(blob, b'OP')
            blob = _write_nums(blob, 2, np.uint64)
            blob = _write_str(blob, b'UNDEF')
            blob = _write_str(blob, b'POLY')
            blob = _write_nums(blob, len(obj['poly']), np.uint64)
            blob = _write_nums(blob, obj['poly'], np.float64)
            blob = _write_str(blob, b'BBOX')
            blob = _write_str(blob, b'RECT1')
            bbox = polygon_to_bbox(obj['poly'])
            l, t, r, b = bbox
            return _write_nums(blob, [l, t, r - l, b - t], np.float64)

        # semantic segmentation
        if 'mask' in obj:
            blob = _write_str(blob, b'MASK')
            blob = _write_nums(blob, len(obj['mask']), np.uint64)
            return _write_nums(blob, obj['mask'], np.uint64)

    raise NotImplementedError


def _gen_one_filter_condition(blob, var_name):
    # generate sigle filter condition
    blob = _write_str(blob, b'FilterCriterion')
    blob = _write_str(blob, b'UsedLabelClasses')
    blob = _write_str(blob, b'IsEqual')
    blob = _write_nums(blob, 10, np.uint32)
    blob = _write_nums(blob, 0, np.uint8)
    blob = _write_str(blob, var_name)
    blob = _write_nums(blob, 0, np.uint8)

    return blob


def _gen_single_filter_blob(var_name):
    blob = bytearray()
    blob = _write_nums(blob, 1, np.uint8)
    blob = _gen_one_filter_condition(blob, var_name)

    return blob


def _gen_multi_filter_blob(var_name_list):
    blob = bytearray()
    blob = _write_nums(blob, 1, np.uint8)
    blob = _write_str(blob, b'LogicalOp')
    blob = _write_nums(blob, 1, np.uint32)
    # params: var_num  represent how many variables are there
    blob = _write_nums(blob, len(var_name_list), np.uint64)
    for idx in range(len(var_name_list)):
        var_name = var_name_list[idx]
        blob = _gen_one_filter_condition(blob, var_name)

    return blob


def gen_filter_blob(filter_name_list):
    if len(filter_name_list) == 1:
        return _gen_single_filter_blob(filter_name_list[0])
    else:
        return _gen_multi_filter_blob(filter_name_list)
