"""
Copyright (C) 2022 JABIL

"""
from functools import partial

import timm
import torch.nn as nn

from pyjvl.core.registry import Registry


class _TimmUniversalEncoder(nn.Module):
    def __init__(self,
                 name='resnet18',
                 pretrained=True,
                 in_channels=3,
                 depth=5,
                 output_stride=32):
        super().__init__()
        kwargs = dict(
            in_chans=in_channels,
            features_only=True,
            output_stride=output_stride,
            pretrained=pretrained,
            out_indices=tuple(range(depth)),
        )

        # not all models support output stride argument, drop it by default
        if output_stride == 32:
            kwargs.pop("output_stride")

        self.model = timm.create_model(name, **kwargs)

        self._in_channels = in_channels
        self._out_channels = [
            in_channels,
        ] + self.model.feature_info.channels()
        self._depth = depth
        self._output_stride = output_stride

    def forward(self, x):
        features = self.model(x)
        features = [
                       x,
                   ] + features
        return features

    @property
    def out_channels(self):
        return self._out_channels

    @property
    def output_stride(self):
        return min(self._output_stride, 2**self._depth)


def _get_encoder_timm(name: str,
                      in_channels=3,
                      depth=5,
                      pretrained=None,
                      output_stride=32) -> _TimmUniversalEncoder:
    return _TimmUniversalEncoder(
        name=name,
        in_channels=in_channels,
        depth=depth,
        output_stride=output_stride,
        pretrained=pretrained is not None,
    )


def register_timm_seg_backbones(register: Registry):
    for model_name in timm.list_models():
        register(
            module=partial(_get_encoder_timm, name=model_name),
            name=model_name,
            package='timm',
        )
