'''
Copyright (C) 2022 JABIL

'''
from random import shuffle
from typing import Iterator, Dict

import numpy as np
from torch.utils.data import BatchSampler, Sampler
from torch.utils.data.sampler import T_co

from .label_info import BaseLabelInfoList


class UniformSampler:
    '''samples elements uniformly
    '''

    def __init__(self, items):
        self.items = items
        self._remain_items = list()

    def __call__(self, k=1):
        k_items = []
        while k > 0 and len(self.items) > 0:
            if len(self._remain_items) <= k:
                items = self.items.copy()
                shuffle(items)
                self._remain_items += items
            k_items += self._remain_items[:k]
            self._remain_items = self._remain_items[k:]
            k -= len(self.items)
        return k_items


class BalanceSampler(Sampler):
    def __init__(self, infos: BaseLabelInfoList, bs: int):
        super().__init__(infos)
        self.infos = infos
        self.bs = bs
        self.single_labels = self.assgin_single_label(self.infos)
        self.by_cls_idxs: Dict[str, UniformSampler] = {}
        labelset = []
        for label in self.infos.labelset():
            idxs = [i for i, _label in enumerate(self.single_labels) if _label == label]
            self.by_cls_idxs[label] = UniformSampler(idxs)
            if len(idxs) > 0:
                labelset.append(label)
        self.labelset_sampler = UniformSampler(labelset)

    def __iter__(self) -> Iterator[T_co]:
        bs_idxs = []
        for _ in range(len(self)):
            if len(bs_idxs) == 0:
                pick_labels = self.labelset_sampler(k=self.bs)
                for lbl in pick_labels:
                    bs_idxs += self.by_cls_idxs[lbl](1)
            idx = bs_idxs.pop()
            yield idx

    @classmethod
    def assgin_single_label(cls, infos: BaseLabelInfoList):
        '''
        eg:
            If an image contains more than one category,
            it is automatically assigned to the category with
            the least number on the entire dataset.
             ___     ___     ___        ___     ___     ___
            |A A|   |  A|   |  C|      |   |   |   |   |   |
            |A  |   |  B|   |   |  ->  | A |   | B |   | C |
            |___|   |___|   |___|      |___|   |___|   |___|

        '''
        dist_info = infos.get_dist()
        label_list = []
        for info in infos:
            labels = info['labels']
            if not labels:
                labels = ['background']
            sinple_img_label_set = list(set(labels))
            if len(sinple_img_label_set) == 1:
                label_list.append(labels[0])
            else:
                min_idx = np.argmin([dist_info[label] for label in sinple_img_label_set])
                label_list.append(sinple_img_label_set[min_idx])
            for label in sinple_img_label_set:
                dist_info[label] -= labels.count(label)
        return label_list

    def __len__(self):
        return len(self.infos)


def batch_sampler_factory(name, infos, bs):
    batch_sampler_class_table = {
        'balance': BalanceSampler,
    }

    assert name in batch_sampler_class_table
    return BatchSampler(BalanceSampler(infos, bs), batch_size=bs, drop_last=True)
