'''
Copyright (C) 2022 JABIL

'''
import cv2
import matplotlib.pyplot as plt
import random
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import BatchSampler, RandomSampler, SequentialSampler
from enum import Enum
from types import FunctionType
from typing import Optional, Callable, Any, Tuple, Union, Mapping, Sequence, List, Dict
from pytorch_lightning.loops import FitLoop
from pyjvl.core.data import DatasetInfo
from pyjvl.core.model import GeneralModel
from pyjvl.core.utilities import tqdm, trange
from pyjvl.core.registry import Registry
from .backbones import ANOMALY_FEATURE_BACKBONES


def _dump_features(features, prefix):
    ok_shape = tuple(features['ok'].shape)
    ng_shape = tuple(features['ng'].shape)
    print(f'{prefix} features: good {ok_shape}, bad {ng_shape}')


def _show_features_and_diffs(features, diffs, max_cnt=1000000):
    fig, axes = plt.subplots(ncols=2, figsize=(16, 4))
    sample_err = diffs['ok']
    fv_complexity = torch.sum(features['ok'], dim=1)
    if sample_err.shape[0] >= max_cnt:
        sample_idxs = np.random.randint(0, sample_err.shape[0]-1, max_cnt)
        sample_err = sample_err[sample_idxs]
        fv_complexity = fv_complexity[sample_idxs]

    axes[0].hist(sample_err.flatten().cpu().numpy(), color='b', alpha=0.5, bins=100)
    axes[1].scatter(fv_complexity, sample_err.flatten(), color='b', alpha=0.5, s=1)

    if len(diffs['ng']) > 0:
        sample_err = diffs['ng']
        fv_complexity = torch.sum(features['ng'], dim=1)
        if sample_err.shape[0] >= max_cnt:
            sample_idxs = np.random.randint(0, sample_err.shape[0]-1, max_cnt)
            sample_err = sample_err[sample_idxs]
            fv_complexity = fv_complexity[sample_idxs]

        axes[0].hist(sample_err.flatten().cpu().numpy(), color='r', alpha=0.5, bins=100)
        axes[1].scatter(fv_complexity, sample_err.flatten(), c='r', alpha=0.5, s=1)
    plt.show()


class UFAD(GeneralModel):
    ''' Unsupervised and Few-Shot anomaly detection model
    '''
    backbones: Registry = ANOMALY_FEATURE_BACKBONES

    def __init__(self,
                 data_info: DatasetInfo = None,
                 backbone: str = 'densenet161',
                 backbone_out_indices=(3,),
                 learning_rate: float = 0.001,
                 batch_size: int = 16656,
                 max_steps: int = 10000,
                 noise_std: float = 0.2,
                 coreset_sampling_ratio: float = 1.0,
                 pretrained: bool = True,
                 optimizer: str = "Adam",
                 **kwargs) -> None:
        '''
        backbone (str): timm backbone
        backbone_out_indices (Tuple[int, ...]): timm backbone feature output indices
        learning_rate (float): init learning rate
        batch_size (int): the batch size of feature dimension
        max_steps: maximum number of steps to train
        noise_std (float): feature noise std
        coreset_sampling_ratio (float): Coreset sampling ratio to subsample embedding.
                    Defaults to 0.1.
        '''
        self.save_hyperparameters()

        super().__init__()
        self.build_model()

    def build_model(self):
        p = self.hparams
        self.feature_extractor = self.get_backbone_from_registry(p.backbone)(pretrained=p.pretrained,
                                                   in_chans=p.data_info.img_channel,
                                                   out_indices=p.backbone_out_indices)
        self.feature_channels = sum(self.feature_extractor.feature_info.channels())
        self.register_buffer('feature_mean', torch.zeros(self.feature_channels))
        self.register_buffer('feature_std', torch.zeros(self.feature_channels))

        self.feature_reconstructer = FeatureReconstructer(self.feature_channels)
        self.feature_diffpredictor = FeatureDiffPredictor(self.feature_channels)

    def train(self, mode=True):
        super().train(mode)
        self.feature_extractor.eval()

    def _extract_ori_feature(self, x):
        with torch.no_grad():
            multi_layer_features = self.feature_extractor(x)
            feature = multi_layer_features[0]

            if len(multi_layer_features) > 1:
                n, c, h, w = feature.shape
                resized_multi_layer_features = [feature]
                for _feature in multi_layer_features[1:]:
                    _feature = F.interpolate(_feature, size=(h, w),
                            mode='bilinear', align_corners=False)
                    resized_multi_layer_features.append(_feature)
                feature = torch.cat(resized_multi_layer_features, dim=1)
            return feature

    def _feature_mapping(self, batch_feature, batch_target, img_shape):
        n, h, w, c = batch_feature.shape
        ng_mask = torch.zeros(n, h, w, dtype=torch.bool)
        ok_mask = torch.zeros(n, h, w, dtype=torch.bool)
        for i, target in enumerate(batch_target):
            mask = target.to_mask(self.hparams.data_info.labelset, img_shape)
            mask = cv2.resize(mask, (w, h))
            ng_mask[i] = torch.from_numpy(mask != 0)
            kernel = np.array([[0, 1, 1, 1, 0],
                               [1, 1, 1, 1, 1],
                               [1, 1, 1, 1, 1],
                               [1, 1, 1, 1, 1],
                               [0, 1, 1, 1, 0]], dtype=np.uint8)
            dilate_mask = cv2.dilate(mask, kernel)
            ok_mask[i] = torch.from_numpy(dilate_mask == 0)
        ok_feature = batch_feature[ok_mask]
        ng_feature = batch_feature[ng_mask]
        return ok_feature, ng_feature

    def _subsample_features(self, features):
        # TODO
        return features

    def extract_ori_features(self, dataloader, prefix):
        ok_ori_features = []
        ng_ori_features = []
        first_batch = True
        with torch.no_grad():
            for batch_img, batch_target in tqdm(dataloader, desc=f'{prefix} Ectract Features:'):
                img_shape = batch_img.shape[2:]
                batch_img = batch_img.to(self.device)
                batch_feature = self._extract_ori_feature(batch_img)
                if first_batch:
                    first_batch = False
                    print(f'{prefix} batch of image shape: {tuple(batch_img.shape)}')
                    print(f'{prefix} batch of feature shape: {tuple(batch_feature.shape)}')
                batch_feature = batch_feature.cpu()
                batch_feature = batch_feature.permute(0,2,3,1)
                ok_feature, ng_feature = self._feature_mapping(batch_feature, batch_target, img_shape)
                ok_ori_features.append(ok_feature)
                ng_ori_features.append(ng_feature)
        ok_ori_features = torch.vstack(ok_ori_features)
        ng_ori_features = torch.vstack(ng_ori_features)
        if self.hparams.coreset_sampling_ratio < 1.0:
            ok_ori_features = self._subsample_features(ok_ori_features)
        return {'ok': ok_ori_features, 'ng': ng_ori_features}

    def _norm_feature(self, feature):
        return torch.tanh((feature - self.feature_mean) / self.feature_std)

    def extract_norm_features(self, dataloader, prefix=''):
        ori_features = self.extract_ori_features(dataloader, prefix)
        self.feature_mean = ori_features['ok'].mean(dim=0)
        self.feature_std = torch.clamp_min(ori_features['ok'].std(dim=0), 1e-6)
        ok_norm_features = self._norm_feature(ori_features['ok'])
        ng_norm_features = self._norm_feature(ori_features['ng'])
        features = {'ok': ok_norm_features, 'ng': ng_norm_features}
        _dump_features(features, prefix)
        return features

    def _fit_loop(self):
        opt_reconstructer, opt_diffpredictor = self.optimizers()

        train_dl = self.trainer.datamodule.train_dataloader()
        val_dl = self.trainer.datamodule.val_dataloader()

        train_features = self.extract_norm_features(train_dl, 'Train')
        val_features = self.extract_norm_features(val_dl, 'Valid')

        self.feature_reconstructer.fit(opt_reconstructer,
                                       self.device,
                                       train_features, val_features,
                                       self.hparams.max_steps,
                                       self.hparams.batch_size,
                                       self.hparams.noise_std)

        train_diffs = self.feature_reconstructer.compute_diffs(train_features,
                                                               self.device,
                                                               self.hparams.batch_size)
        val_diffs = self.feature_reconstructer.compute_diffs(val_features,
                                                             self.device,
                                                             self.hparams.batch_size)
        _show_features_and_diffs(val_features, val_diffs)

        self.feature_diffpredictor.fit(opt_diffpredictor,
                                       self.device,
                                       train_features, train_diffs,
                                       val_features, val_diffs,
                                       self.hparams.max_steps,
                                       self.hparams.batch_size,
                                       self.hparams.noise_std)

        val_pdiffs = self.feature_diffpredictor.compute_diffs(val_features,
                                                              val_diffs,
                                                              self.device,
                                                              self.hparams.batch_size)
        _show_features_and_diffs(val_features, val_pdiffs)

    def forward(self, batch_img):
        batch_feature = self._extract_ori_feature(batch_img)
        batch_feature = batch_feature.permute(0,2,3,1)
        n, h, w, c = batch_feature.shape
        batch_feature = batch_feature.reshape(-1, c)
        batch_feature = self._norm_feature(batch_feature)
        batch_rec_diff = self.feature_reconstructer.compute_diff(batch_feature)
        pred_diff = self.feature_diffpredictor.compute_diff(batch_feature, batch_rec_diff)
        pred_diff = pred_diff.reshape(n, h, w)
        return pred_diff.abs()

    def training_step(self, batch: Any, batch_idx: int) -> Any:
        raise NotImplementedError

    def configure_optimizers(self):
        from torch import optim
        optimizer_fn = self.get_optimizer_from_registry(self.hparams.optimizer.lower())
        opt_reconstructer = optimizer_fn(self.feature_reconstructer.parameters(),
                lr=self.hparams.learning_rate)
        opt_diffpredictor = optimizer_fn(self.feature_diffpredictor.parameters(),
                lr=self.hparams.learning_rate)
        self.trainer.fit_loop = _CustomFitLoop()
        return opt_reconstructer, opt_diffpredictor

    def predict(self, x, v_min=0, v_max=10.0, border_coef=1.618, border_ratio=0.05):
        '''
        x (torch.tensor (n, c, h, w)): input image

        v_min (float): clip v_min
        v_max (float: clip v_max
        border_coef (float): Image boundary weakening factor, 1.618 means significant weakening,
                                 1.0 means no weakening
        border_ratio (0.05): border_size / image_size

        out: amap (numpy.ndarry NxHxW): 0 ~ 1.0
        '''
        x = x.to(self.device)
        amap = self.forward(x).cpu().numpy()
        amap = UFAD.post_process(amap, v_min=v_min, v_max=v_max,
                border_coef=border_coef, border_ratio=border_ratio)
        return amap

    @classmethod
    def post_process(cls, amap, v_min=0, v_max=1.0, border_coef=1.618, border_ratio=0.05):
        '''
        amap (numpy.ndarray NxHxW): model outputs
        v_min (float): clip v_min
        v_max (float: clip v_max
        border_coef (float): Image boundary weakening factor, 1.618 means significant weakening,
                                 1.0 means no weakening
        border_ratio (0.05): border_size / image_size
        out: amap (numpy.ndarry NxHxW): 0 ~ 1.0
        '''
        bw = int(amap.shape[-1] * border_ratio)
        bh = int(amap.shape[-2] * border_ratio)
        amap[:, :bh] /= np.sqrt(border_coef)
        amap[:, :2 * bh] /= np.sqrt(border_coef)
        amap[:, -bh:] /= np.sqrt(border_coef)
        amap[:, -2 * bh:] /= np.sqrt(border_coef)
        amap[:, :bw] /= np.sqrt(border_coef)
        amap[:, :, :2 * bw] /= np.sqrt(border_coef)
        amap[:, :, -bw:] /= np.sqrt(border_coef)
        amap[:, :, -2 * bw:] /= np.sqrt(border_coef)
        amap = (amap - v_min) / (v_max - v_min)
        amap = np.clip(amap, 0.0, 1.0)
        return amap


class _CustomFitLoop(FitLoop):
    def run(self):
        self.trainer.lightning_module._fit_loop()


class FeatureReconstructer(nn.Module):
    def __init__(self, in_channels, dropout_rate=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_channels, in_channels//2),
                                 nn.BatchNorm1d(in_channels//2),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels//2, in_channels//4),
                                 nn.BatchNorm1d(in_channels//4),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels//4, in_channels//8),
                                 nn.BatchNorm1d(in_channels//8),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels//8, in_channels//4),
                                 nn.BatchNorm1d(in_channels//4),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels//4, in_channels//2),
                                 nn.BatchNorm1d(in_channels//2),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels//2, in_channels),
                                 nn.Tanh())
        self.loss_function = nn.MSELoss()

    def forward(self, x):
        return self.net(x)

    def compute_loss(self, x):
        rec_x = self.forward(x)
        return self.loss_function(x, rec_x)

    def compute_diff(self, x):
        rec_x = self.forward(x)
        diff = (rec_x - x).abs()
        diff = diff.norm(dim=1)
        return diff

    def compute_diffs(self, features, device, batch_size):
        self.eval()
        rec_diffs = dict()
        for key, _features in features.items():
            if _features.shape[0] > 0:
                sampler = BatchSampler(SequentialSampler(_features), batch_size, False)
                diffs = []
                with torch.no_grad():
                    for idxs in tqdm(sampler, leave=False):
                        batch_feature = _features[idxs]
                        diff = self.compute_diff(batch_feature.to(device)).cpu()
                        diffs.append(diff)
                diffs = torch.cat(diffs)
                rec_diffs[key] = diffs
            else:
                rec_diffs[key] = torch.zeros(0)
        return rec_diffs

    def fit(self, optimizer, device, train_features, val_features, max_steps, batch_size, noise_std):
        train_batch_sampler = BatchSampler(RandomSampler(train_features['ok']),
                batch_size, drop_last=True)
        val_batch_sampler = BatchSampler(RandomSampler(val_features['ok']),
                batch_size, drop_last=True)

        t_bar = trange(max_steps, nrows=1, desc='FeatureReconstructer')
        loss_history = [1e3] * 10
        last_min_loss = 1e3
        loss_not_reduce_steps = 0
        for i in t_bar:
            idxs = next(iter(train_batch_sampler))
            batch_feature = train_features['ok'][idxs].to(device)
            feature_noise = torch.randn_like(batch_feature)
            feature_noise.mul_(noise_std)
            batch_feature.add_(feature_noise)
            batch_feature.clamp_(-1.0, 1.0)
            optimizer.zero_grad()
            loss = self.compute_loss(batch_feature)
            loss.backward()
            optimizer.step()
            loss_history.pop(0)
            loss_history.append(loss)
            mean_loss = sum(loss_history) / len(loss_history)
            if i % 100 == 0:
                idxs = next(iter(val_batch_sampler))
                batch_feature = val_features['ok'][idxs].to(device)
                self.eval()
                with torch.no_grad():
                    val_loss = self.compute_loss(batch_feature)
                self.train()
                t_bar.set_postfix_str(f'train_loss: {mean_loss:.6f}, val_loss: {val_loss:.6f}')
            loss_not_reduce_steps += 1
            if mean_loss < (last_min_loss + 1e-3):
                last_min_loss = mean_loss
                loss_not_reduce_steps = 0
            if loss_not_reduce_steps > 500:
                break


class FeatureDiffPredictor(nn.Module):
    def __init__(self, in_channels, dropout_rate=0.2):
        super().__init__()
        inter_channel_num = max(16, in_channels // 16)
        self.net = nn.Sequential(nn.Linear(in_channels, inter_channel_num),
                                 nn.BatchNorm1d(inter_channel_num),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(inter_channel_num, inter_channel_num//2),
                                 nn.BatchNorm1d(inter_channel_num//2),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(inter_channel_num//2, 1),
                                 nn.ReLU())
        self.loss_function = nn.L1Loss()

    def forward(self, x):
        return self.net(x)

    def compute_loss(self, x, rec_x_diff):
        pred_x_diff = self.forward(x)
        pred_x_diff = pred_x_diff.view(-1, 1)
        rec_x_diff = rec_x_diff.view(-1, 1)
        return self.loss_function(pred_x_diff, rec_x_diff)

    def compute_diff(self, x, rec_x_diff):
        pred_x_diff = self.forward(x)
        pred_x_diff = pred_x_diff.flatten()
        rec_x_diff = rec_x_diff.flatten()
        diff = pred_x_diff - rec_x_diff
        return diff

    def compute_diffs(self, features, diffs, device, batch_size):
        self.eval()
        rec_diffs = dict()
        for key, _features in features.items():
            if _features.shape[0] > 0:
                sampler = BatchSampler(SequentialSampler(_features), batch_size, False)
                pdiffs = []
                with torch.no_grad():
                    for idxs in tqdm(sampler, leave=False):
                        batch_feature = _features[idxs]
                        batch_diff = diffs[key][idxs]
                        diff = self.compute_diff(batch_feature.to(device), batch_diff.to(device)).cpu()
                        pdiffs.append(diff)
                pdiffs = torch.cat(pdiffs)
                rec_diffs[key] = pdiffs
            else:
                rec_diffs[key] = torch.zeros(0)
        return rec_diffs

    def fit(self, optimizer, device, train_features, train_diffs,
            val_features, val_diffs, max_steps, batch_size, noise_std):
        train_ok_batch_sampler = BatchSampler(RandomSampler(train_features['ok']),
                batch_size, drop_last=True)
        train_ng_batch_sampler = None
        if len(train_features['ng']) > 0:
            train_ng_batch_sampler = BatchSampler(RandomSampler(train_features['ng']),
                    batch_size//4, drop_last=False)

        val_ok_batch_sampler = BatchSampler(RandomSampler(val_features['ok']),
                batch_size, drop_last=True)
        val_ng_batch_sampler = None
        if len(val_features['ng']) > 0:
            val_ng_batch_sampler = BatchSampler(RandomSampler(val_features['ng']),
                    batch_size, drop_last=False)

        t_bar = trange(max_steps, nrows=1, desc='FeatureDiffPredictor')
        loss_history = [1e3] * 10
        last_min_loss = 1e3
        loss_not_reduce_steps = 0
        for i in t_bar:
            ok_idxs = next(iter(train_ok_batch_sampler))
            batch_ok_feature = train_features['ok'][ok_idxs].to(device)
            batch_ok_diff = train_diffs['ok'][ok_idxs].to(device)
            if train_ng_batch_sampler is not None:
                ng_idxs = next(iter(train_ng_batch_sampler))
                batch_ng_feature = train_features['ng'][ng_idxs].to(device)
                batch_ng_feature[:] = 100
                batch_ng_diff = train_diffs['ng'][ng_idxs].to(device)
                batch_feature = torch.vstack([batch_ok_feature, batch_ng_feature])
                batch_diff = torch.concat([batch_ok_diff, batch_ng_diff])
            else:
                batch_feature = batch_ok_feature
                batch_diff = batch_ok_diff
            feature_noise = torch.randn_like(batch_feature) * noise_std
            batch_feature = batch_feature + feature_noise
            batch_feature.clamp_(-1.0, 1.0)
            optimizer.zero_grad()
            loss = self.compute_loss(batch_feature, batch_diff)
            loss.backward()
            optimizer.step()
            loss_history.pop(0)
            loss_history.append(loss)
            mean_loss = sum(loss_history) / len(loss_history)
            if i % 100 == 0:
                ok_idxs = next(iter(val_ok_batch_sampler))
                batch_ok_feature = val_features['ok'][ok_idxs].to(device)
                batch_ok_diff = val_diffs['ok'][ok_idxs].to(device)
                if val_ng_batch_sampler is not None:
                    ng_idxs = next(iter(val_ng_batch_sampler))
                    batch_ng_feature = val_features['ng'][ng_idxs].to(device)
                    batch_ng_diff = val_diffs['ng'][ng_idxs].to(device)
                self.eval()
                with torch.no_grad():
                    val_ok_loss = self.compute_loss(batch_ok_feature, batch_ok_diff)
                    val_ng_loss = 0
                    if val_ng_batch_sampler is not None:
                        val_ng_loss = self.compute_loss(batch_ng_feature, batch_ng_diff)
                self.train()
                t_bar.set_postfix_str(f'train_loss: {mean_loss:.6f}, val_ok_loss: {val_ok_loss:.6f}, val_ng_loss: {val_ng_loss:.6f}')
            loss_not_reduce_steps += 1
            if mean_loss < (last_min_loss + 1e-3):
                last_min_loss = mean_loss
                loss_not_reduce_steps = 0
            if loss_not_reduce_steps > 500:
                break

