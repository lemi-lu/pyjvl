'''
Copyright (C) 2022 JABIL

'''
from copy import deepcopy
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from .batch_sampler import batch_sampler_factory


def _collate_fn_without_tfm(batch):
    img_b, info_b = [], []
    for item in batch:
        img_b.append(item['img'])
        info_b.append(item['info'])
    img_b = torch.stack(img_b)
    return img_b, info_b


def _get_collate_fn_with_tfm(tfm):
    def _collate_fn_with_tfm(batch):
        img_b, info_b = _collate_fn_without_tfm(batch)
        img_b, info_b = tfm(img_b, info_b)
        return img_b, info_b

    return _collate_fn_without_tfm if tfm is None else _collate_fn_with_tfm


class DefaultDataModule(pl.LightningDataModule):
    '''
    '''

    def __init__(self, dataset,
                 bs=8,
                 num_workers=4,
                 train_batch_sampler='balance',
                 train_batch_tfm=None,
                 val_batch_tfm=None,
                 num_background=None,
                 **kwargs):
        super().__init__()
        dataset.sanity_check()
        self.dataset = deepcopy(dataset)
        self.dataset.infos = self.dataset.infos.get_ground_truth_infos()
        self.bs = bs
        self.num_workers = num_workers
        self.train_collate_fn = _get_collate_fn_with_tfm(train_batch_tfm)
        self.val_collate_fn = _get_collate_fn_with_tfm(val_batch_tfm)
        import platform
        if num_workers >= 2 and 'persistent_workers' not in kwargs and 'Windows' in platform.platform():
            kwargs['persistent_workers'] = True
        self._kwargs = kwargs
        self.dataset.update_infos_image_size()
        self.train_dataset = self.dataset.filter_by_split_type('train')
        self.val_dataset = self.dataset.filter_by_split_type('val')
        self.test_dataset = self.dataset.filter_by_split_type('test')

        if isinstance(train_batch_sampler, str):
            train_batch_sampler = batch_sampler_factory(train_batch_sampler,
                                                        self.train_dataset.infos,
                                                        bs,
                                                        num_background=num_background)
        self.train_batch_sampler = train_batch_sampler

    def train_dataloader(self):
        if self.train_batch_sampler is None:
            return DataLoader(self.train_dataset,
                              batch_size=self.bs,
                              shuffle=True,
                              num_workers=self.num_workers,
                              collate_fn=self.train_collate_fn,
                              drop_last=True, **self._kwargs)
        else:
            return DataLoader(self.train_dataset,
                              batch_sampler=self.train_batch_sampler,
                              num_workers=self.num_workers,
                              collate_fn=self.train_collate_fn,
                              **self._kwargs)

    def val_dataloader(self):
        return DataLoader(self.val_dataset,
                          batch_size=self.bs,
                          shuffle=False,
                          num_workers=self.num_workers,
                          collate_fn=self.val_collate_fn,
                          drop_last=False, **self._kwargs)

    def test_dataloader(self):
        return DataLoader(self.test_dataset,
                          batch_size=self.bs,
                          shuffle=False,
                          num_workers=self.num_workers,
                          collate_fn=self.val_collate_fn,
                          drop_last=False, **self._kwargs)
