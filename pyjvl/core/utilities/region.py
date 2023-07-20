'''
Copyright (C) 2022 JABIL

'''
import numpy as np
import math
import cv2
import copy

__all__ = ['polygon_to_mask', 'mask_to_polygon', 'mask_to_polygons',
           'mask_to_rle', 'rle_to_mask', 'polygon_to_bbox', 'calc_polygon_iou', 'rle_to_polygons',
           'rle_to_box', 'box_to_rle', 'rle_scale', 'mask_to_box', 'mask_to_boxes', 'box_scale']


def _cnt_to_polygon(cnt):
    from shapely import geometry
    try:
        poly = geometry.Polygon(cnt.reshape(-1, 2))
    except ValueError:
        return []

    ignore_types = (geometry.LineString,
                    geometry.MultiLineString,
                    geometry.point.Point,
                    geometry.MultiPoint,
                    geometry.GeometryCollection)
    if isinstance(poly, geometry.Polygon):
        poly = geometry.MultiPolygon([poly])
    elif isinstance(poly, geometry.MultiPolygon):
        pass
    elif isinstance(poly, ignore_types):
        # polygons that become (one or more) lines/points after clipping
        # are here ignored
        poly = geometry.MultiPolygon([])
    else:
        raise Exception(
            "Got an unexpected result of type %s from Shapely for "
            "image (%d, %d) and polygon %s. This is an internal error. "
            "Please report." % (type(poly))
        )

    max_area = 0
    max_poly = None
    for poly_inter_shapely in poly.geoms:
        area = poly_inter_shapely.area
        if area > max_area:
            max_area = area
            max_poly = poly_inter_shapely

    if max_poly is None:
        return []

    return np.array(list(max_poly.exterior.coords)[::-1][:-1], dtype=np.float64).reshape(-1, 2)


def polygon_to_mask(poly):
    '''
    in:
        poly (np.ndarray): (N x 2), eg: [[x1,y1], [x2,y2], ... ]
    out:
        mask (np.ndarray): H x W
    '''
    from PIL import Image, ImageDraw
    poly = np.array(poly, dtype=np.float64).reshape(-1, 2)
    _, _, r, b = polygon_to_bbox(poly)
    mask = Image.new('L', (int(r + 1), int(b + 1)), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.polygon(poly.flatten().tolist(), outline=255, fill=255)
    return np.array(mask)


def mask_to_polygon(mask):
    ''' Select the outer contour of the maximum connected area
    in:
        mask (np.ndarray): H x W
    out:
        poly (np.ndarray): (N x 2), eg: [[x1,y1], [x2,y2], ... ]
    '''
    mask = mask.astype(np.uint8)
    ret = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = ret[0] if len(ret) != 3 else ret[1]
    if not contours:
        return []
    areas = np.array([cv2.contourArea(cnt) for cnt in contours])
    cnt = contours[areas.argmax()]
    poly = _cnt_to_polygon(cnt)
    return poly


def _cnt_to_box(cnt):
    cnt = cnt.reshape(-1, 2)
    l = cnt[:, 0].min()
    t = cnt[:, 1].min()
    r = cnt[:, 0].max() + 1
    b = cnt[:, 1].max() + 1
    return [l, t, r, b]


def mask_to_box(mask):
    mask = mask.astype(np.uint8)
    ret = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = ret[0] if len(ret) != 3 else ret[1]
    if not contours:
        return []
    areas = np.array([cv2.contourArea(cnt) for cnt in contours])
    cnt = contours[areas.argmax()]
    return _cnt_to_box(cnt)


def mask_to_boxes(mask):
    mask = mask.astype(np.uint8)
    ret = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = ret[0] if len(ret) != 3 else ret[1]
    if not contours:
        return []
    boxes = [_cnt_to_box(cnt) for cnt in contours]
    return boxes


def box_scale(box, w_scale_ratio, h_scale_ratio):
    l, t, r, b = box
    return (l * w_scale_ratio, t * h_scale_ratio, r * w_scale_ratio, b * h_scale_ratio)


def mask_to_polygons(mask, area_threshold=25):
    ''' according to the connectivity of Mask region, return list of polygon for each sub mask.
    In:
        mask (np.ndarray): H x W

    Out:
        polygons (list of poly): [[[x1,y1],[x2,y2],...], [[x1,y1],[x2,y2],...], ...]
    '''
    mask = mask.astype(np.uint8)
    ret = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contours = ret[0] if len(ret) != 3 else ret[1]
    if not contours:
        return []
    polygons = []
    for cnt in contours:
        if cv2.contourArea(cnt) > area_threshold:
            poly = _cnt_to_polygon(cnt)
            polygons.append(poly)
    return polygons


def mask_to_rle(mask):
    ''' convert mask to single run-length-encoding region.
    in:
        mask (np.ndarray): H x W
    out:
        rle (np.ndarray, np.uint64): (N x 3), eg: [[xs1, xe1, y1], [xs2, xe2, y2], ....]
    '''
    row_sum = mask.sum(axis=1)
    rle = []
    cols = mask.shape[1]
    for row, _sum in enumerate(row_sum):
        if _sum != 0:
            row_data = mask[row]
            starts = np.r_[0, np.flatnonzero(row_data[1:] != row_data[:-1]) + 1]
            lengths = np.diff(np.r_[starts, cols])
            values = row_data[starts]
            for xs, length, value in zip(starts, lengths, values):
                if value != 0:
                    rle.append([xs, xs + length - 1, row])
    return np.array(rle, dtype=np.uint64).reshape(-1, 3)


def rle_to_mask(rle, img_shape=None):
    ''' convert single run-length-encoding region to mask.
    in:
        rle (np.ndarray): (N x 3), eg: [[xs1, xe1, y1], [xs2, xe2, y2], ....]
    out:
        mask (np.ndarray): H x W
    '''
    rle = np.array(rle, dtype=np.int64).reshape(-1, 3)
    rle = rle.clip(min=0)
    if img_shape is None:
        width = int(max(rle[:, 1])) + 1
        height = int(max(rle[:, 2])) + 1
    else:
        width = img_shape[1]
        height = img_shape[0]
    rle[:, :2] = rle[:, :2].clip(max=width - 1)
    rle[:, 2] = rle[:, 2].clip(max=height - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    rle = rle.tolist()
    for xs, xe, y in rle:
        mask[y, xs:xe + 1] = 1
    return mask


def rle_to_polygons(rle, area_threshold=25):
    return mask_to_polygons(rle_to_mask(rle), area_threshold)


def polygon_to_bbox(poly):
    ''' get polygon bounding box.
    in:
        poly (np.ndarray): (N x 2), eg: [[x1,y1], [x2,y2], ... ]
    out:
        bbox (list): [l, t, r, b]
    '''
    poly = np.array(poly).reshape(-1, 2)
    x = poly[:, 0]
    y = poly[:, 1]
    l, r, t, b = min(x), max(x), min(y), max(y)
    return [float(l), float(t), float(r), float(b)]


def calc_polygon_iou(poly1, poly2):
    from shapely.geometry import Polygon
    polygon1 = Polygon(poly1)
    polygon2 = Polygon(poly2)
    intersect = polygon1.intersection(polygon2).area
    union = polygon1.union(polygon2).area
    iou = intersect / (union + 1e-12)
    return iou


def box_to_rle(box, image_size=None):
    ''' convert box to rle
    in:
        box (tuple of int): l, t, r, b
        image_size (H, W)
    out:
        rle (np.ndarray, np.uint64): (N x 3), eg: [[xs1, xe1, y1], [xs2, xe2, y2], ....]
    '''
    rle = []
    l, t, r, b = np.uint64(box)
    if image_size is not None:
        r = min(r, image_size[1] - 1)
        b = min(b, image_size[0] - 1)
    for y in range(t, int(b + 1)):
        rle.append([l, (r + 1), y])
    return np.array(rle, dtype=np.uint64).reshape(-1, 3)


def rle_to_box(rle):
    ''' convert rle to box
    in:
        rle (np.ndarray, np.uint64): (N x 3), eg: [[xs1, xe1, y1], [xs2, xe2, y2], ....]
    out:
        box (tuple of int): l, t, r, b
    '''
    rle = np.array(rle, dtype=np.uint64).reshape(-1, 3)
    l = rle[:, 0].min()
    t = rle[:, 2].min()
    r = rle[:, 1].max()
    b = rle[:, 2].max()
    return (l, t, r, b)


def rle_to_crop_mask(rle):
    ''' convert single run-length-encoding region to cropped mask.
    in:
        rle (np.ndarray): (N x 3), eg: [[xs1, xe1, y1], [xs2, xe2, y2], ....]
    out:
        mask (np.ndarray): H x W
        left_top (tuple): (left, top)
    '''
    l, t, r, b = rle_to_box(rle)
    mask = np.zeros((int(b - t + 1), int(r - l + 1)), dtype=np.uint8)
    rle = rle.tolist()
    for xs, xe, y in rle:
        mask[int(y - t), int((xs - l)):int((xe - l) + 1)] = 1
    return mask, (l, t)


def crop_mask_to_rle(mask, left_top):
    ''' convert cropped mask to single run-length-encoding region.
    in:
        mask (np.ndarray): H x W
        left_top (tuple): (left, top)
    out:
        rle (np.ndarray, np.uint64): (N x 3), eg: [[xs1, xe1, y1], [xs2, xe2, y2], ....]
    '''
    rle = mask_to_rle(mask)
    rle[:, :2] += left_top[0]
    rle[:, 2] += left_top[1]
    return rle


def rle_scale(rle, w_scale_ratio, h_scale_ratio):
    def merge_rle_rows(rows):
        if not rows:
            return []
        rows.sort(key=lambda x: x[0])
        merged = [rows[0]]
        for row in rows[1:]:
            if row[0] <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], row[1])
            else:
                merged.append(row)
        return merged

    if len(rle) == 0:
        return rle
    if w_scale_ratio == 1 and h_scale_ratio == 1:
        return rle

    rle = rle * np.array([w_scale_ratio, w_scale_ratio, h_scale_ratio])
    rle = np.round(rle).astype("uint64").tolist()
    h_max_gap = math.ceil(h_scale_ratio)

    # Process duplicate parts
    new_rle = []
    rle_one_row = []
    y_list = [rle[0][2]]
    for row in range(len(rle)):
        if rle[row][2] != y_list[-1]:
            y_list.append(rle[row][2])
            new_rle = new_rle + merge_rle_rows(rle_one_row)
            rle_one_row = []
        rle_one_row.append(rle[row])
    new_rle = new_rle + merge_rle_rows(rle_one_row)
    # Process interpolation
    if h_max_gap <= 1:
        return np.array(new_rle).astype("uint64")
    new_rle2 = []
    index = 0
    for row in range(len(new_rle)):
        if new_rle[row][2] != y_list[index]:
            index += 1

        new_rle2.append(new_rle[row])
        if index + 1 < len(y_list):
            gap = y_list[index + 1] - y_list[index]
            if gap <= h_max_gap:
                for i in range(y_list[index] + 1, y_list[index + 1]):
                    tmp_row = copy.deepcopy(new_rle[row])
                    tmp_row[2] = i
                    new_rle2.append(tmp_row)

    sorted_rle = sorted(new_rle2, key=lambda x: (x[2], x[0]))
    return np.array(sorted_rle).astype("uint64")
