'''
Copyright (C) 2022 JABIL

'''
__all__ = ['open_img', 'save_img', 'get_img_shape']


def open_img(path, mode=None):
    '''
    In:
        path: img path
        mode: one of [None, 'L', 'RGB']
    Out:
        img (np.ndarray)
    '''
    from PIL import Image
    import warnings
    import numpy as np

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # EXIF warning from TiffPlugin
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        img = Image.open(path)
        if mode and img.mode != mode:
            img = img.convert(mode)
    return np.asarray(img)


def save_img(img, path, mode=None, img_quality=95):
    '''
    in:
        img (np.ndarray)
        path: img_path
    '''
    from PIL import Image
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(img, mode).save(path, quality=img_quality)


def get_img_shape(img_path):
    '''
    in:
        img_path (str or Path):
    Out:
        img_shape (tuple): (H, W) or (H, W, C)
    '''
    from PIL import Image
    try:
        img = Image.open(img_path)
    except FileNotFoundError:
        print(f'FileNotFound: {img_path}')
        return (0, 0)

    if img.mode == 'L':
        img_shape = (img.height, img.width)
    elif img.mode == 'RGB':
        img_shape = (img.height, img.width, 3)
    else:
        img_shape = (img.height, img.width, img.mode)
    return img_shape
