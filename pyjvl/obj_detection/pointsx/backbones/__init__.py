'''
Copyright (C) 2022 JABIL

'''
from pyjvl.core.registry import Registry
from ...core.backbones import register_timm_fpn_backbones

REPPOINTS_BACKBONES = Registry("reppoints_backbones")
register_timm_fpn_backbones(REPPOINTS_BACKBONES)
