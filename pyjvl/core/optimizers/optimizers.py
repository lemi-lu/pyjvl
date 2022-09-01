'''
Copyright (C) 2022 JABIL

'''

from functools import partial
from inspect import isclass
from typing import Callable, List
from torch import optim
from pyjvl.core.registry import Registry

_OPTIMIZERS_REGISTRY = Registry("optimizer")

_optimizers: List[Callable] = []
for n in dir(optim):
    _optimizer = getattr(optim, n)

    if isclass(_optimizer) and _optimizer != optim.Optimizer and issubclass(_optimizer, optim.Optimizer):
        _optimizers.append(_optimizer)

for fn in _optimizers:
    name = fn.__name__.lower()
    if name == "sgd":

        def wrapper(fn, parameters, lr=None, **kwargs):
            if lr is None:
                raise TypeError("The `learning_rate` argument is required when the optimizer is SGD.")
            return fn(parameters, lr, **kwargs)

        fn = partial(wrapper, fn)
    _OPTIMIZERS_REGISTRY(fn, name=name)


try:
    import torch_optimizer

    _torch_optimizers: List[Callable] = []
    for n in dir(torch_optimizer):
        _optimizer = getattr(torch_optimizer, n)

        if isclass(_optimizer) and issubclass(_optimizer, optim.Optimizer):
            _torch_optimizers.append(_optimizer)

    for fn in _torch_optimizers:
        name = fn.__name__.lower()
        if name not in _OPTIMIZERS_REGISTRY:
            _OPTIMIZERS_REGISTRY(fn, name=name)
except Exception as e:
    pass
