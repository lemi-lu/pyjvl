import numpy as np


ALL_TYPES = {
        'tuple': None,
        'list': None,
        'dict': None,
        'set': None,
        'int': None,
        'float': None,
        'str': None,
        'Image': np.empty(0),
        'ReferenceSystem': None,
        'Point': None,
        'Line': None,
        'RotRect': None,
        'Circle': None,
        'Arc': None,
        'FitParam': None,
}


def create_type(_type_str):
    from pyjvl._C.libjvl import ReferenceSystem, Point, Line, RotRect, Circle, Arc, FitParam
    assert _type_str in ALL_TYPES

    _v = ALL_TYPES[_type_str]
    if _v is not None:
        return _v
    return eval(f'{_type_str}()')


def types_name():
    return list(ALL_TYPES.keys())


SUPPORTED_CONVERSIONS = {
       tuple: [str, list, set],
       str: [tuple, float, list, int, set],
       float: [str, int],
       list: [tuple, str, set],
       dict: [tuple, str, list, set],
       int: [str, float],
       set: [tuple, str, list],
}

def type_is_compatible(type_src, type_dst):
    '''
    check type_src can convert to type_dst
    '''
    if type_src == type_dst:
        return True
    if type_src in SUPPORTED_CONVERSIONS:
        return type_dst in SUPPORTED_CONVERSIONS[type_src]
    return False
