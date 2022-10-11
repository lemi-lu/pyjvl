'''
Copyright (C) 2022 JABIL

'''

from pyjvl.core.registry import Registry
from pyjvl.obj_detection.core.backbones import register_timm_fpn_backbones

ROTATE_YOLOX_BACKBONES = Registry("rotate_yolox_backbones")
register_timm_fpn_backbones(ROTATE_YOLOX_BACKBONES)
