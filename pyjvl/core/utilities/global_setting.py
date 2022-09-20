'''
Copyright (C) 2022 JABIL

'''
import os, sys
from PIL import Image


# no image size limit
Image.MAX_IMAGE_PIXELS = None

# default num of threads for OMP
os.environ['OMP_NUM_THREADS'] = str(os.cpu_count()//2)


def _in_notebook():
    "Check if the code is running in a jupyter notebook"
    try:
        from IPython import get_ipython
        shell = get_ipython().__class__.__name__
        if shell == 'ZMQInteractiveShell':
            import IPython
            return IPython.__version__ >= '6.0.0'
        elif shell == 'TerminalInteractiveShell': return False
        else: return False
    except NameError: return False


IN_NOTEBOOK = _in_notebook()


__all__ = ['set_gpu_visible', 'IN_NOTEBOOK']


def set_gpu_visible(devices):
    '''
    devices (int or str): 0 or '0,1,2,3'
    '''
    if 'torch' in sys.modules:
        print('You should call `set_gpu_visible(...)` before `import torch`!!!')
    os.environ["CUDA_VISIBLE_DEVICES"] = str(devices)
