'''
Copyright (C) 2022 JABIL

'''
import numpy as np
from random import shuffle
from torch.utils.data import BatchSampler, SequentialSampler


class UniformSampler:
    '''samples elements uniformly
    '''
    def __init__(self, items):
        self.items = items
        self._remain_items = list()

    def __call__(self, k=1):
        import copy
        k_items = []
        while k > 0:
            if len(self._remain_items) <= k:
                items = self.items.copy()
                shuffle(items)
                self._remain_items += items
            k_items += self._remain_items[:k]
            self._remain_items = self._remain_items[k:]
            k -= len(self.items)
        return k_items


class BalanceBatchSampler(BatchSampler):
    '''Mini-batch sampler balance each category
    '''
    def __init__(self, infos, bs):
        samper = SequentialSampler(infos)
        super().__init__(samper, batch_size=bs, drop_last=True)
        self.infos = infos
        self.bs = bs
        self.labelset_sampler = UniformSampler(self.infos.labelset())
        label_list = self.assgin_single_label(infos)
        self.by_category_sampler = {}
        for label in self.infos.labelset():
            idxs = [i for i, _label in enumerate(label_list) if _label == label]
            sampler = UniformSampler(idxs)
            self.by_category_sampler[label] = sampler

    def assgin_single_label(self, infos):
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
                labels = ['backgroud']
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
        return len(self.infos) // self.bs

    def __iter__(self):
        for _ in range(len(self)):
            pick_labelset = self.labelset_sampler(self.bs)
            batch = []
            for label in pick_labelset:
                idxs = self.by_category_sampler[label](1)
                batch += idxs
            yield batch


def batch_sampler_factory(name, infos, bs):
    batch_sampler_class_table = {
        'balance': BalanceBatchSampler,
    }

    assert name in batch_sampler_class_table

    return batch_sampler_class_table[name](infos, bs)
