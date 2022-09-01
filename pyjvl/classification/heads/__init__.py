from pyjvl.core.registry import Registry
from pyjvl.classification.heads.linear_head import LinearHead

CLASSIFIER_HEADS = Registry("classifier_heads")

CLASSIFIER_HEADS(LinearHead, name="linear")
