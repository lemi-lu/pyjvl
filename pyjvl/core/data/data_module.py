'''
Copyright (C) 2022 JABIL

'''
import torch
from torch.utils.data import DataLoader
import pytorch_lightning as pl


def _collate_fn_without_tfm(batch):
    img_b, info_b = tuple(zip(*batch))
    img_b = torch.stack(img_b)
    return img_b, info_b


def _get_collate_fn_with_tfm(tfm):
    def _collate_fn_with_tfm(batch):
        img_b, info_b = tuple(zip(*batch))
        img_b = torch.stack(img_b)
        img_b, info_b = tfm(img_b, info_b)
        return batch
    return _collate_fn_without_tfm if tfm is None else _collate_fn_with_tfm


class DefaultDataModule(pl.LightningDataModule):
    '''
    '''
    def __init__(self, dataset,
            bs=8, num_workers=4,
            batch_sampler='balance',
            train_batch_tfm=None,
            val_batch_tfm=None, **kwargs):
        self.dataset = dataset
        self.bs = bs
        self.num_workers = num_workers
        if isinstance(batch_sampler, str):
            batch_sampler = None #TODO: BatchSamplerFactory(batch_sampler)
        self.batch_sampler = batch_sampler
        self.train_collate_fn = _get_collate_fn_with_tfm(train_batch_tfm)
        self.val_collate_fn = _get_collate_fn_with_tfm(val_batch_tfm)
        self._kwargs = kwargs
        self.train_dataset = self.dataset.filter_by_split_type('train')
        self.val_dataset = self.dataset.filter_by_split_type('val')
        self.test_dataset = self.dataset.filter_by_split_type('test')

    def train_dataloader(self):
        return DataLoader(self.train_dataset,
                          batch_size=self.bs,
                          shuffle=True,
                          batch_sampler = self.batch_sampler,
                          num_workers = self.num_workers,
                          collate_fn = self.train_collate_fn,
                          drop_last = True, **self._kwargs)

    def val_dataloader(self):
        return DataLoader(self.val_dataset,
                          batch_size=self.bs,
                          shuffle=False,
                          batch_sampler = self.batch_sampler,
                          num_workers = self.num_workers,
                          collate_fn = self.val_collate_fn,
                          drop_last = False, **self._kwargs)

    def test_dataloader(self):
        return DataLoader(self.test_dataset,
                          batch_size=self.bs,
                          shuffle=False,
                          batch_sampler = self.batch_sampler,
                          num_workers = self.num_workers,
                          collate_fn = self.val_collate_fn,
                          drop_last = False, **self._kwargs)
