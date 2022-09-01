import inspect
from typing import Callable, List

from torch.optim import lr_scheduler
from torch.optim.lr_scheduler import (
    _LRScheduler,  # noqa: F401
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    CyclicLR,
    MultiStepLR,
    ReduceLROnPlateau,
    StepLR,
)

from pyjvl.core.registry import Registry

_SCHEDULERS_REGISTRY = Registry("scheduler")
_STEP_SCHEDULERS = (StepLR, MultiStepLR, CosineAnnealingLR, CyclicLR, CosineAnnealingWarmRestarts)

schedulers: List[_LRScheduler] = []
for n in dir(lr_scheduler):
    sched = getattr(lr_scheduler, n)

    if inspect.isclass(sched) and sched != _LRScheduler and issubclass(sched, _LRScheduler):
        schedulers.append(sched)

# Adding `ReduceLROnPlateau` separately as it is subclassed from `object` and not `_LRScheduler`.
schedulers.append(ReduceLROnPlateau)

for scheduler in schedulers:
    interval = "step" if issubclass(scheduler, _STEP_SCHEDULERS) else "epoch"
    _SCHEDULERS_REGISTRY(scheduler, name=scheduler.__name__.lower(), interval=interval)
