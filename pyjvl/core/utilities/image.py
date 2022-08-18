'''
Copyright (C) 2022 JABIL

'''
__all__ = ['open_img', 'save_img']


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
