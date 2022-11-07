'''
Copyright (C) 2022 JABIL

'''
from functools import partial, lru_cache
from typing import Tuple, List

import timm
from torch import nn
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool

from pyjvl.core.registry import Registry
from pyjvl.core.blacklists.timm_backbones import BLACKLIST


def remove_last_active_layer(m: nn.Module):
    keys = list(m._modules.keys())
    last_m = m._modules[keys[-1]]
    if len(list(last_m._modules.keys())) > 0:
        return remove_last_active_layer(last_m)

    if not hasattr(last_m, 'weight'):
        m._modules[keys[-1]] = nn.Identity()


@lru_cache(maxsize=None)
def _fn_timm_feature_extractor(name: str,
                 in_chans=3,
                 out_indices=(3,),
                 pretrained=True,
                 **kwargs) -> Tuple[nn.Module, List[str], List]:
    backbone = timm.create_model(name, in_chans=in_chans, out_indices=out_indices,
                                 pretrained=pretrained,
                                 exportable=True,
                                 features_only=True,
                                 **kwargs)
    #remove_last_active_layer(backbone)
    return backbone


def register_timm_feature_extractor_backbones(register: Registry):
    for model_name in timm.list_models():
        if model_name not in BLACKLIST:
            register(
                module=partial(_fn_timm_feature_extractor, name=model_name),
                name=model_name,
                package='timm',
            )
