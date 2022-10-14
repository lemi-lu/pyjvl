'''
Copyright (C) 2022 JABIL

'''

import numpy as np
import math

__all__ = ['get_polygon_center', 'get_polygon_perimeter', 'get_polygon_area', 'get_polygon_circularity',
           'get_compactness', 'get_distance', 'get_mask_center', 'get_mask_area', 'get_region_center',
           'get_region_area']


def get_distance(p, q):
    return math.sqrt((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2)


def get_polygon_center(polygon):
    area = 0
    start_p = polygon[0]
    triangle_area_lst = []
    triangle_center_lst = []
    for id in range(2, len(polygon)):
        p = polygon[id - 1]
        q = polygon[id]
        v1 = (p[0] - start_p[0], p[1] - start_p[1])
        v2 = (q[0] - start_p[0], q[1] - start_p[1])
        triangle_area = v1[0] * v2[1] - v1[1] * v2[0]
        triangle_area_lst.append(triangle_area)
        triangle_center_lst.append([(start_p[0] + p[0] + q[0]) / 3, (start_p[1] + p[1] + q[1]) / 3])
        area += triangle_area
    triangle_center_lst = np.array(triangle_center_lst)
    triangle_area_lst = np.array(triangle_area_lst)
    center = np.sum(triangle_center_lst * triangle_area_lst[:, None], axis=0) / (area+1e-8)
    return center


def get_polygon_perimeter(polygon):
    perimeter = 0
    for id in range(1, len(polygon)):
        p = polygon[id - 1]
        q = polygon[id]
        distance = get_distance(p, q)
        perimeter += distance
    p = polygon[0]
    q = polygon[-1]
    perimeter += get_distance(p, q)
    return perimeter


def get_polygon_area(polygon):
    area = 0
    start_p = polygon[0]
    for id in range(2, len(polygon)):
        p = polygon[id - 1]
        q = polygon[id]
        v1 = (p[0] - start_p[0], p[1] - start_p[1])
        v2 = (q[0] - start_p[0], q[1] - start_p[1])
        area += v1[0] * v2[1] - v1[1] * v2[0]
    return abs(area / 2)


def get_compactness(area, perimeter):
    return perimeter * perimeter / (4 * area * math.pi + 1e-8)


def get_polygon_circularity(polygon, area, center):
    max_distance = 0
    for point in polygon:
        max_distance = max(max_distance, get_distance(point, center))
    return area / (max_distance ** 2 * math.pi + 1e-8)


def get_mask_center(mask):
    x_sum = np.sum(mask, axis=0)
    y_sum = np.sum(mask, axis=1)
    a_sum = np.sum(x_sum) + 1e-8
    x_scale = np.arange(mask.shape[1])
    y_scale = np.arange(mask.shape[0])
    center_x = np.sum(x_sum * x_scale) / a_sum
    center_y = np.sum(y_sum * y_scale) / a_sum
    center = (center_x.item(), center_y.item())
    return center


def get_mask_area(mask):
    return np.sum(mask).item()


def get_region_center(region):
    max_y = 0
    max_x = 0
    for r in region:
        max_x = max(max_x, r[1] + 1)
        max_y = max(max_y, r[2] + 1)
    x_array = np.zeros(int(max_x.item()))
    y_array = np.zeros(int(max_y.item()))
    for r in region:
        y_array[r[2]] += r[1] - r[0] + 1
        x_array[r[0]:r[1]] += 1
    x_scale = np.arange(x_array.shape[0])
    y_scale = np.arange(y_array.shape[0])
    a_sum = np.sum(x_array) + 1e-8
    center_x = np.sum(x_array * x_scale) / a_sum
    center_y = np.sum(y_array * y_scale) / a_sum
    center = (center_x.item(), center_y.item())
    return center


def get_region_area(region):
    area = 0
    for r in region:
        area += r[1] - r[0] + 1
    return area
