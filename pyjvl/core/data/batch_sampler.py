'''
Copyright (C) 2022 JABIL

'''
from random import shuffle
from torch.utils.data import BatchSampler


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
        self.infos = infos
        self.bs = bs
        self.labelset_sampler = UniformChoicer(self.infos.labelset())
        self.by_category_sampler = {}
        # TODO: 1. get label dist
        # TODO: 2. get all idxs for the category with the least number
        # TODO: 3. remove used idxs
        # TODO: repeat 1 -> 2 -> 3, until there is no data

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
