'''
Copyright (C) 2022 JABIL

'''
from functools import partial
from typing import Tuple, List

import timm
from torch import nn
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool

from pyjvl.core.registry import Registry
from pyjvl.core.blacklists.timm_backbones import BLACKLIST


class _TIMMBackboneWithFPN(nn.Module):

    def __init__(self, name="swsl_resnet18",
                 in_chans=3,
                 out_indices=(1, 2, 3),
                 out_channel=256,
                 last_maxpool=True,
                 pretrained=True,
                 **kwargs):
        super().__init__()

        self.backbone = timm.create_model(name,
                                          features_only=True,
                                          in_chans=in_chans,
                                          pretrained=pretrained,
                                          out_indices=out_indices,
                                          **kwargs)
        extra_blocks = LastLevelMaxPool() if last_maxpool else None
        self.fpn = FeaturePyramidNetwork(self.backbone.feature_info.channels(),
                                         out_channel,
                                         extra_blocks)
        self.out_channel = out_channel
        self.featmap_names = [str(i) for i in range(len(out_indices))]
        self.featmap_reductions = [self.backbone.feature_info.info[i]['reduction'] for i in out_indices]
        if last_maxpool:
            self.featmap_names += ['pool']
            self.featmap_reductions += [int(self.featmap_reductions[-1] * 2)]

    def forward(self, x):
        x = self.backbone(x)
        dict_x = {}
        for i, xi in enumerate(x):
            dict_x[str(i)] = xi
        o = self.fpn(dict_x)
        return o


def _fn_timm_fpn(name: str,
                 in_chans=3,
                 out_indices=(1, 2, 3),
                 out_channel=256,
                 last_maxpool=True,
                 pretrained=True,
                 **kwargs) -> Tuple[nn.Module, List[str], List]:
    backbone = _TIMMBackboneWithFPN(name, in_chans, out_indices,
                                    out_channel, last_maxpool,
                                    pretrained, **kwargs)
    return backbone, backbone.featmap_names, backbone.featmap_reductions


def register_timm_fpn_backbones(register: Registry):
    for model_name in timm.list_models():
        if model_name not in BLACKLIST:
            register(
                module=partial(_fn_timm_fpn, name=model_name),
                name=model_name + "_fpn",
                package='timm',
            )
