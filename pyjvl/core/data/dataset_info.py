'''
Copyright (C) 2022 JABIL

'''
__all__ = ['DatasetInfo']


class DatasetInfo:
    """One class which contains `Dataset` attr as fallow:
        - labelset: List[str] label set in dataset.
        - img_channel: int    the channels of image in the dataset.
        - multi_label: bool   whether contains multi labels in one image
    """

    def __init__(self, labelset, img_channel=3, multi_label=True):
        self.labelset = labelset
        self.img_channel = img_channel
        self.multi_label = multi_label

    def __repr__(self):
        return f"(labelset={self.labelset}, img_channel={self.img_channel}, multi_label={self.multi_label})"
