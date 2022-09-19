'''
Copyright (C) 2022 JABIL

'''
from copy import deepcopy
from typing import Any, Tuple, Optional, List, Union, Dict, Callable

import pytorch_lightning as pl
import torch.nn as nn
from pytorch_lightning.utilities.types import _LRScheduler
from torch.optim import Optimizer

from pyjvl.core.optimizers.optimizers import _OPTIMIZERS_REGISTRY
from pyjvl.core.optimizers.schedulers import _SCHEDULERS_REGISTRY
from pyjvl.core.registry import Registry
from pyjvl.core.utilities.apply_func import get_callable_dict


class GeneralModel(pl.LightningModule):
    """General model.

    """

    optimizers_registry: Registry = _OPTIMIZERS_REGISTRY
    lr_schedulers_registry: Registry = _SCHEDULERS_REGISTRY

    def __init__(self,
                 learning_rate: float = None,
                 optimizer: str = "Adam",
                 lr_scheduler: Union[str, Callable] = None,
                 metrics=None,
                 ):
        super().__init__()
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

        self.train_metrics = nn.ModuleDict({} if metrics is None else get_callable_dict(metrics))
        self.val_metrics = nn.ModuleDict({} if metrics is None else get_callable_dict(deepcopy(metrics)))
        self.test_metrics = nn.ModuleDict({} if metrics is None else get_callable_dict(deepcopy(metrics)))
        self.learning_rate = learning_rate

        self.save_hyperparameters("learning_rate",
                                  "optimizer",
                                  "lr_scheduler",
                                  ignore=["model", "backbone", "head", "proxy"])

    def configure_optimizers(self) -> Union[Optimizer, Tuple[List[Optimizer], List[_LRScheduler]]]:
        """Implement how optimizer and optionally learning rate schedulers should be configured."""

        optimizers_kwargs: Dict[str, Any] = {}
        if isinstance(self.optimizer, str):
            optimizer_fn = self.get_optimizer_from_registry(self.optimizer.lower())
        else:
            raise TypeError(f"The optimizer must be a str. but get {type(self.optimizer)}")

        if self.learning_rate is not None:
            optimizers_kwargs["lr"] = self.learning_rate

        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        optimizer: Optimizer = optimizer_fn(model_parameters, **optimizers_kwargs)
        if self.lr_scheduler is not None:
            return self._instantiate_lr_scheduler(optimizer, self.learning_rate,
                                                  self.trainer.max_steps,
                                                  self.trainer.max_epochs)
        return optimizer

    @classmethod
    def available_optimizers(cls) -> List[str]:
        """Returns a list containing the keys of the available Optimizers."""
        registry: Optional[Registry] = getattr(cls, "optimizers_registry", None)
        if registry is None:
            return []
        return registry.available_keys()

    @classmethod
    def available_lr_schedulers(cls) -> List[str]:
        """Returns a list containing the keys of the available LR schedulers."""
        registry: Optional[Registry] = getattr(cls, "lr_schedulers_registry", None)
        if registry is None:
            return []
        return registry.available_keys()

    @classmethod
    def available_backbones(cls, ) -> List[str]:
        registry: Optional[Registry] = getattr(cls, "backbones", None)
        if registry is not None:
            return registry.available_keys()
        return []

    @classmethod
    def available_heads(cls) -> List[str]:
        registry: Optional[Registry] = getattr(cls, "heads", None)
        if registry is None:
            return []
        return registry.available_keys()

    @classmethod
    def get_backbone_from_registry(cls, backbone_key: str) -> nn.Module:
        if backbone_key not in cls.available_backbones():
            raise KeyError(
                f"Can not find backbone with key: {backbone_key}, "
                f"available backbones could be one of {cls.available_backbones()}, "
            )
        registry: Optional[Registry] = getattr(cls, "backbones", None)
        return registry.get(backbone_key)

    @classmethod
    def get_head_from_registry(cls, head_key: str) -> Any:
        if head_key not in cls.available_heads():
            raise KeyError(
                f"Can not find head with key: {head_key}, "
                f"available head could be one of {cls.available_heads()}"
            )
        registry: Optional[Registry] = getattr(cls, "heads", None)
        return registry.get(head_key)

    @classmethod
    def get_optimizer_from_registry(cls, optimizer_key: str) -> Optimizer:
        if optimizer_key.lower() not in cls.available_optimizers():
            raise KeyError(
                f"Can not find optimizer with key: {optimizer_key}, "
                f"available optimizers could be one of {cls.available_optimizers()}, "
            )
        optimizer_fn = cls.optimizers_registry.get(optimizer_key.lower())
        return optimizer_fn

    @classmethod
    def get_lr_scheduler_from_registry(cls, lr_scheduler_key: str) -> Dict[str, Any]:
        if lr_scheduler_key.lower() not in cls.available_lr_schedulers():
            raise KeyError(
                f"Can not find scheduler with key: {lr_scheduler_key}, "
                f"available schedulers could be one of {cls.available_lr_schedulers()}, "
            )
        lr_scheduler_fn = cls.lr_schedulers_registry.get(lr_scheduler_key.lower(),
                                                         with_arguments=True)
        return deepcopy(lr_scheduler_fn)

    def _instantiate_lr_scheduler(self, optimizer: Optimizer, learning_rate:float,
                                  max_steps: int, max_epochs: int) -> Dict[str, Any]:

        # set `interval` according to `max_steps` and `max_epochs` config.
        if max_steps == -1 or max_steps is None:
            interval = "epoch"
            if max_epochs is None or max_epochs == -1:
                rounds = 1000
            else:
                rounds = max_epochs
        else:
            interval = "step"
            rounds = max_steps


        default_scheduler_config = {
            "scheduler": None,
            "name": None,
            "interval": interval,
            "frequency": 1,
            "monitor": None,
            "strict": True,
        }
        if isinstance(self.lr_scheduler, str):
            lr_scheduler_data = self.get_lr_scheduler_from_registry(self.lr_scheduler)
            lr_scheduler_fn = lr_scheduler_data.module
            lr_scheduler_config = default_scheduler_config
            ls_scheduler_presets = deepcopy(lr_scheduler_data.kwargs)
            for key, value in lr_scheduler_config.items():
                lr_scheduler_config[key] = ls_scheduler_presets.pop(key, None) or value

        elif isinstance(self.lr_scheduler, Callable):
            lr_scheduler_fn = self.lr_scheduler
            lr_scheduler_config = default_scheduler_config
        else:
            raise TypeError(f"The scheduler must be a str or callable object. but get {type(self.lr_scheduler)}")

        # Return a scheduler config or callable
        lr_scheduler: Union[_LRScheduler, Dict[str, Any]] = lr_scheduler_fn(optimizer=optimizer,
                                                                            learning_rate=learning_rate,
                                                                            rounds = rounds)

        if isinstance(lr_scheduler, Dict):
            return lr_scheduler

        lr_scheduler_config["scheduler"] = lr_scheduler
        return {
            "optimizer": optimizer,
            "lr_scheduler": lr_scheduler_config
        }
