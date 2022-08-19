'''
Copyright (C) 2022 JABIL

'''
__all__ = ['list_files', 'list_imgs', 'delete_invalid_imgs']


def _list_files(p, f, extensions):
    from pathlib import Path
    import os.path as osp
    if isinstance(extensions, str):
        extensions = [extensions]
    low_extensions = [e.lower() for e in extensions] if extensions is not None else None
    res = [Path(p) / Path(o) for o in f if not o.startswith('.')
           and (extensions is None or '.' + o.split(".")[-1].lower() in low_extensions)]
    return res


def list_files(path, recurse=True, extensions=None, followlinks=True):
    '''
    in:
        path (directory path): '/path/of/dir'
        recurse (bool)
        extensions (list): ['.jpg', '.png', ...]
        followlinks (bool):
    out: ['/path/of/dir/a.txt', '/path/of/dir/b/c.xml', ...]
    '''
    import os
    if recurse:
        res = []
        for p, _, f in os.walk(path, followlinks=followlinks):
            res += _list_files(p, f, extensions)
        return res
    else:
        f = [o for o in os.listdir(path)]
        return _list_files(path, f, extensions)


def list_imgs(path, check_ext=True, recurse=True, followlinks=True):
    '''
    in:
        path (directory path): '/path/of/img_dir'
        check_ext (bool)
        recurse (bool)
        followlinks (bool)
    out: ['/path/of/img_dir/a.png', '/path/of/img_dir/b/c.jpg', ...]
    '''
    import mimetypes
    IMAGE_EXTENSIONS = set(k for k, v in mimetypes.types_map.items() if v.startswith('image/'))
    return list_files(path, extensions=(IMAGE_EXTENSIONS if check_ext else None),
                      recurse=recurse, followlinks=followlinks)


def delete_invalid_imgs(path, recurse=True, followlinks=True, check_img_data=False):
    '''
    Delete all invalid images from the directory.

    in:
        path (directory path): '/path/of/img_dir'
        check_ext (bool)
        recurse (bool)
        followlinks (bool)
    '''
    from PIL import Image

    all_imgs = list_imgs(path, recurse=recurse, followlinks=followlinks)
    invalid_list = list()
    for img_path in all_imgs:
        try:
            with Image.open(img_path) as im:
                if check_img_data:
                    _ = im.getdata()
        except Exception as e:
            invalid_list.append(img_path)
    return invalid_list
