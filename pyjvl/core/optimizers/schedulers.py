import inspect
from functools import partial
from typing import List

from pyjvl.core.registry import Registry
from torch.optim import lr_scheduler, Optimizer
from torch.optim.lr_scheduler import (
    _LRScheduler,  # noqa: F401
    CosineAnnealingLR,
    CosineAnnealingWarmRestarts,
    CyclicLR,
    MultiStepLR,
    ReduceLROnPlateau,
    StepLR,
    ExponentialLR
)

_SUPPORTED_SCHEDULERS = ["constantlr", "steplr", "cosineannealinglr",
                         "cycliclr", "multisteplr", "reducelronplateau",
                         "exponentiallr"]


def _config_lr_scheduler(scheduler, optimizer: Optimizer, learning_rate: float, rounds: int):
    """fill default scheduler strategy."""
    lr = 1e-3 if learning_rate is None else learning_rate
    name = scheduler.__name__.lower()

    if name == "steplr":
        return StepLR(optimizer, step_size=max(1, rounds // 3), gamma=0.1)
    elif name.lower() == "cosineannealinglr":
        return CosineAnnealingLR(optimizer, T_max=max(1, rounds // 10))
    elif name.lower() == "cosineannealingwarmrestarts":
        return CosineAnnealingWarmRestarts(optimizer, T_0=min(rounds, 5), T_mult=2)
    elif name.lower() == "cycliclr":
        return CyclicLR(optimizer, base_lr=lr * 0.1, max_lr=lr)
    elif name.lower() == "multisteplr":
        return MultiStepLR(optimizer, milestones=[max(1, int(rounds * 0.1)),
                                                  max(1, int(rounds * 0.3)),
                                                  max(1, int(rounds * 0.5))], gamma=0.1)
    elif name.lower() == "exponentiallr":
        return ExponentialLR(optimizer, gamma=0.9)
    else:
        return scheduler(optimizer)


_SCHEDULERS_REGISTRY = Registry("scheduler")
# _STEP_SCHEDULERS = (StepLR, MultiStepLR, CosineAnnealingLR, CyclicLR, CosineAnnealingWarmRestarts)

schedulers: List[_LRScheduler] = []
for n in dir(lr_scheduler):
    sched = getattr(lr_scheduler, n)

    if inspect.isclass(
            sched) and sched.__name__.lower() in _SUPPORTED_SCHEDULERS and sched != _LRScheduler and issubclass(
        sched, _LRScheduler):
        schedulers.append(sched)

# Adding `ReduceLROnPlateau` separately as it is subclassed from `object` and not `_LRScheduler`.
schedulers.append(ReduceLROnPlateau)

for scheduler in schedulers:
    _SCHEDULERS_REGISTRY(module=partial(_config_lr_scheduler, scheduler),
                         name=scheduler.__name__.lower())
