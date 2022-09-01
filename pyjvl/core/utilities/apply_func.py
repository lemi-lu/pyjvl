'''
Copyright (C) 2022 JABIL

'''
from typing import Union, Callable, Mapping, Sequence, Dict
import torch.nn as nn


def get_callable_name(fn: Union[Callable, object]) -> str:
    return getattr(fn, "__name__", fn.__class__.__name__).lower()


def get_callable_dict(fn: Union[nn.Module, Callable, Mapping, Sequence]) -> Union[Dict, Mapping]:
    if isinstance(fn, nn.Module):
        return nn.ModuleDict({get_callable_name(fn): fn})
    if isinstance(fn, Mapping):
        return fn
    if isinstance(fn, Sequence):
        return {get_callable_name(f): f for f in fn}
    if callable(fn):
        return {get_callable_name(fn): fn}
