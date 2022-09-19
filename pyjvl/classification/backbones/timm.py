'''
Copyright (C) 2022 JABIL

'''
from functools import partial
from typing import Tuple

import timm
from torch import nn

from pyjvl.core.registry import Registry
from pyjvl.core.blacklists.timm_backbones import BLACKLIST

class _TimmBackbone(nn.Module):

    def __init__(self, timm_backbone: nn.Module):
        super().__init__()
        self.backbone = timm_backbone

    def forward(self, x):
        return self.backbone.forward_features(x)


def _fn_timm(name: str,
             pretrained: bool = True,
             num_classes: int = 0,
             **kwargs) -> Tuple[nn.Module, int]:
    backbone = timm.create_model(name, pretrained, num_classes=num_classes, **kwargs)
    num_features = backbone.num_features
    backbone = _TimmBackbone(backbone)
    return backbone, num_features


def register_timm_backbones(register: Registry):
    for model_name in timm.list_models():
        if model_name not in BLACKLIST:
            register(
                module=partial(_fn_timm, model_name),
                name=model_name,
                package='timm',
            )
