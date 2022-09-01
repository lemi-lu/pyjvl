from .timm import register_timm_backbones
from pyjvl.core.registry import Registry

CLASSIFIER_BACKBONES = Registry("classifier_backbones")

register_timm_backbones(CLASSIFIER_BACKBONES)