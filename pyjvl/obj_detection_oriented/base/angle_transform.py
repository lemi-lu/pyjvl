'''
Copyright (C) 2022 JABIL

'''
import numpy as np


def norm_angle(angle, angle_range=None):
    """Limit the range of angles. in radian.

    Args:
        angle (ndarray): shape(n, ).
        angle_range (Str): angle representations.

    Returns:
        angle (ndarray): shape (n, ).
    """
    if angle_range == 'oc':
        return angle
    elif angle_range == 'le135':
        return (angle + np.pi / 4) % np.pi - np.pi / 4  # [-pi/4, 3*pi/4)
    elif angle_range in ['le90', 'le']:
        return (angle + np.pi / 2) % np.pi - np.pi / 2  # [-pi/2, pi/2)
    else:
        return (angle + np.pi) % np.pi - np.pi  # [-pi, pi)
