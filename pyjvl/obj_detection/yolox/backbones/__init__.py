from pyjvl.core.registry import Registry
from ...core.backbones import register_timm_fpn_backbones

YOLOX_BACKBONES = Registry("yolox_backbones")
register_timm_fpn_backbones(YOLOX_BACKBONES)
