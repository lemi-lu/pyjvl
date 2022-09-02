from pyjvl.core.registry import Registry
from pyjvl.classification.heads.linear_head import LinearHead
from pyjvl.classification.heads.attn_head import AttnHead

CLASSIFIER_HEADS = Registry("classifier_heads")

CLASSIFIER_HEADS(LinearHead, name="linear")
CLASSIFIER_HEADS(AttnHead, name="attn")
