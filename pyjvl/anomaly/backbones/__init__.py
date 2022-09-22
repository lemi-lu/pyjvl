'''
Copyright (C) 2022 JABIL

'''
from pyjvl.core.registry import Registry
from .timm_feature_extractor import register_timm_feature_extractor_backbones

ANOMALY_FEATURE_BACKBONES = Registry("anomaly_feature_backbones")
register_timm_feature_extractor_backbones(ANOMALY_FEATURE_BACKBONES)

