'''
Copyright (C) 2022 JABIL

'''
from .imports import os, trange


__all__ = ['thread_pool']


def _warp_func(func, items, idxs, cb):
    for i in idxs:
        try:
            item = items[i]
            if func:
                func(item)
            cb(i)
        except Exception as e:
            print(e)


def thread_pool(func, items, num_workers='auto'):
    '''
    in:
        func (callable): task func for each item
            def _func(item):
                pass
        items (Iterator): input data for each task func
        num_workers: number of worker ('auto' is half of cpu number)

    out:
        idxs (list): list of item index which raise Exception when process it
    '''
    if len(items) == 0:
        return []

    if len(items) == 1:
        try:
            func(items[0])
        except Exception as e:
            print(e)
            return [0]
        return []

    import concurrent.futures

    if isinstance(num_workers, str) and num_workers == 'auto':
        num_workers = os.cpu_count()//2

    assert isinstance(num_workers, int)

    item_idxs = list(range(len(items)))
    worker_item_idxs = [item_idxs[i::num_workers] for i in range(num_workers)]
    with trange(len(items), leave=False, delay=1) as t:
        def _update_cb(i):
            item_idxs.remove(i)
            t.update()

        with concurrent.futures.ThreadPoolExecutor(num_workers) as e:
            for i in range(num_workers):
                e.submit(_warp_func, func, items, worker_item_idxs[i], _update_cb)

        # retry for failed item
        if item_idxs:
            _warp_func(func, items, item_idxs[:], _update_cb)
    return item_idxs
