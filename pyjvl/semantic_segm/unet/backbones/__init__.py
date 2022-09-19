"""
Copyright (C) 2022 JABIL

"""
from pyjvl.semantic_segm.core.encoders import register_timm_seg_backbones
from pyjvl.core.registry import Registry

UNET_BACKBONES = Registry("unet_backbones")
register_timm_seg_backbones(UNET_BACKBONES)
