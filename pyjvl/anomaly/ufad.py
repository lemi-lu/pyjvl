'''
Copyright (C) 2022 JABIL

'''
from copy import deepcopy
from torch import nn
import torch.nn.functional as F
from torch.utils.data import BatchSampler, RandomSampler, SequentialSampler
from typing import Any, List, Dict
from pytorch_lightning.loops import FitLoop
from torch.utils.data import DataLoader
from pyjvl.core.data import DatasetInfo, ObjDetectionLabelInfoList, AnomalyLabelInfoList
from pyjvl.core.model import GeneralModel
from pyjvl.core.utilities import *
from pyjvl.core.registry import Registry
from .backbones import ANOMALY_FEATURE_BACKBONES
from tqdm import auto


def _dump_features(features, prefix):
    ok_shape = tuple(features['ok'].shape)
    ng_shape = tuple(features['ng'].shape)
    mem_size = ((ok_shape[0] * ok_shape[1] + ng_shape[0] * ng_shape[1]) * 4) / (1024 ** 3)
    print(f'{prefix} features: good {ok_shape}, bad {ng_shape} mem_size: {mem_size} Gb')


def _show_features_and_diffs(features, diffs, max_cnt=1000000):
    fig, axes = plt.subplots(ncols=2, figsize=(16, 3))
    sample_err = diffs['ok']
    fv_complexity = torch.sum(features['ok'], dim=1)
    if sample_err.shape[0] >= max_cnt:
        sample_idxs = np.random.randint(0, sample_err.shape[0] - 1, max_cnt)
        sample_err = sample_err[sample_idxs]
        fv_complexity = fv_complexity[sample_idxs]

    axes[0].hist(sample_err.flatten().cpu().numpy(), color='b', alpha=0.5, bins=100)
    axes[1].scatter(fv_complexity, sample_err.flatten(), color='b', alpha=0.5, s=1)

    if len(diffs['ng']) > 0:
        sample_err = diffs['ng']
        fv_complexity = torch.sum(features['ng'], dim=1)
        if sample_err.shape[0] >= max_cnt:
            sample_idxs = np.random.randint(0, sample_err.shape[0] - 1, max_cnt)
            sample_err = sample_err[sample_idxs]
            fv_complexity = fv_complexity[sample_idxs]

        axes[0].hist(sample_err.flatten().cpu().numpy(), color='r', alpha=0.5, bins=100)
        axes[1].scatter(fv_complexity, sample_err.flatten(), c='r', alpha=0.5, s=1)
    plt.show(block=False)


def _show_fv_hist(fv, prefix, seed=1234, max_cnt=100000):
    np.random.seed(seed)
    fig, axes = plt.subplots(ncols=6, nrows=1, figsize=(16, 2))
    sample_fv = fv
    if sample_fv.shape[0] >= max_cnt:
        sample_fv = sample_fv[np.random.randint(0, sample_fv.shape[0] - 1, max_cnt)]

    sample_ch = np.random.choice(sample_fv.shape[1], 6, replace=False)
    for i, ax in enumerate(axes):
        fv_i = sample_ch[i]
        _ = ax.hist(sample_fv[:, i].cpu().numpy(), bins=100)
        ax.set_title(prefix + f' F: {fv_i}')
    plt.show(block=False)


class UFAD(GeneralModel):
    ''' Unsupervised Feature Anomaly Detection model
    '''
    backbones: Registry = ANOMALY_FEATURE_BACKBONES

    def __init__(self,
                 data_info: DatasetInfo = None,
                 backbone: str = 'eca_nfnet_l0',
                 backbone_out_indices=(3,),
                 learning_rate: float = 0.001,
                 batch_size: int = 2048,
                 max_steps: int = 20000,
                 noise_std: float = 0.2,
                 pretrained: bool = True,
                 optimizer: str = "Adam",
                 early_stop_patience_steps: int = 4000,
                 min_score_ok_percent: float = 99.8,
                 train_data_resampling_ratio: float = 1.0,
                 show=True,
                 **kwargs) -> None:
        '''
        backbone (str): timm backbone, see UFAD.available_backbones()
        backbone_out_indices (Tuple[int, ...]): timm backbone feature output indices
        learning_rate (float): init learning rate
        batch_size (int): the batch size of feature dimension
        max_steps: maximum number of steps to train
        noise_std (float): feature noise std
        optimizer (str): see UFAD.available_optimizers()
        early_stop_patience_steps (int): number of training step if model loss not
                    reduce then traning need stop.
        min_score_ok_percent (float): ok percent for calculate min score
        train_data_resampling_ratio (float): resampling training dataset for data augmentation
        '''
        self.hparams.update({
            'data_info': data_info,
            'backbone': backbone,
            'backbone_out_indices': backbone_out_indices,
            'learning_rate': learning_rate,
            'batch_size': batch_size,
            'max_steps': max_steps,
            'noise_std': noise_std,
            'pretrained': pretrained,
            'optimizer': optimizer,
            'early_stop_patience_steps': early_stop_patience_steps,
            'min_score_ok_percent': min_score_ok_percent,
            'train_data_resampling_ratio': train_data_resampling_ratio
        })

        super().__init__()
        self.show = show
        self.build_model()

    def build_model(self):
        p = self.hparams
        self.feature_extractor = self.get_backbone_from_registry(p.backbone)(pretrained=p.pretrained,
                                                                             in_chans=p.data_info.img_channel,
                                                                             out_indices=p.backbone_out_indices)
        self.feature_channels = sum(self.feature_extractor.feature_info.channels())
        self.register_buffer('feature_mean', torch.zeros(self.feature_channels))
        self.register_buffer('feature_std', torch.zeros(self.feature_channels))
        self.register_buffer('min_score', torch.zeros(1))

        self.feature_reconstructer = FeatureReconstructer(self.feature_channels)
        self.feature_diffpredictor = FeatureDiffPredictor(self.feature_channels)

    def train(self, mode=True):
        super().train(mode)
        self.feature_extractor.eval()

    def extract_ori_feature(self, x):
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
        ''' feature mapping to good/bad/ignore
        '''
        n, h, w, c = batch_feature.shape
        ng_mask = torch.zeros(n, h, w, dtype=torch.bool)
        ok_mask = torch.zeros(n, h, w, dtype=torch.bool)
        for i, target in enumerate(batch_target):
            mask = target.to_c1_mask(target.to_mask(self.hparams.data_info.labelset, img_shape))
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

    def extract_ori_features(self, dataloader, prefix):
        ok_ori_features = []
        ng_ori_features = []
        first_batch = True
        with torch.no_grad():
            total_cnt = int(self.hparams.train_data_resampling_ratio * len(dataloader))
            dl_iter = iter(dataloader)
            for _ in auto.tqdm(range(total_cnt), desc=f'{prefix} Extract Features:'):
                try:
                    batch_img, batch_target = next(dl_iter)
                except StopIteration:
                    dl_iter = iter(dataloader)
                    batch_img, batch_target = next(dl_iter)

                img_shape = batch_img.shape[2:]
                batch_img = batch_img.to(self.device)
                batch_feature = self.extract_ori_feature(batch_img)
                if first_batch:
                    first_batch = False
                    print(f'{prefix} batch of image shape: {tuple(batch_img.shape)}')
                    print(f'{prefix} batch of feature shape: {tuple(batch_feature.shape)}')
                batch_feature = batch_feature.cpu()
                batch_feature = batch_feature.permute(0, 2, 3, 1)
                ok_feature, ng_feature = self._feature_mapping(batch_feature, batch_target, img_shape)
                ok_ori_features.append(ok_feature)
                ng_ori_features.append(ng_feature)
        ok_ori_features = torch.vstack(ok_ori_features)
        ng_ori_features = torch.vstack(ng_ori_features)
        return {'ok': ok_ori_features, 'ng': ng_ori_features}

    def _norm_feature(self, feature):
        return torch.tanh((feature - self.feature_mean) / self.feature_std)

    def extract_norm_features(self, dataloader, prefix=''):
        ori_features = self.extract_ori_features(dataloader, prefix)
        if prefix == 'Train':
            self.feature_mean = ori_features['ok'].mean(dim=0)
            self.feature_std = torch.clamp_min(ori_features['ok'].std(dim=0), 1e-6)
            print('feature_mean[:8]:', self.feature_mean[:8])
            print('feature_std[:8]:', self.feature_std[:8])
        ok_norm_features = self._norm_feature(ori_features['ok'])
        ng_norm_features = self._norm_feature(ori_features['ng'])
        if self.show:
            _show_fv_hist(ori_features['ok'], 'Origin')
        features = {'ok': ok_norm_features, 'ng': ng_norm_features}
        _dump_features(features, prefix)
        return features

    def _fit_loop(self):
        opt_reconstructer, opt_diffpredictor = self.optimizers()

        train_dl = self.trainer.datamodule.train_dataloader()
        train_features = self.extract_norm_features(train_dl, 'Train')
        self.feature_reconstructer.fit(opt_reconstructer,
                                       self.device,
                                       train_features,
                                       self.hparams.max_steps,
                                       self.hparams.batch_size,
                                       self.hparams.noise_std,
                                       self.hparams.early_stop_patience_steps)
        train_diffs = self.feature_reconstructer.compute_diffs(train_features,
                                                               self.device,
                                                               self.hparams.batch_size)
        if self.show:
            _show_features_and_diffs(train_features, train_diffs)
        self.feature_diffpredictor.fit(opt_diffpredictor,
                                       self.device,
                                       train_features, train_diffs,
                                       self.hparams.max_steps,
                                       self.hparams.batch_size,
                                       self.hparams.noise_std,
                                       self.hparams.early_stop_patience_steps)

        train_pdiffs = self.feature_diffpredictor.compute_diffs(train_features,
                                                                train_diffs,
                                                                self.device,
                                                                self.hparams.batch_size)
        self.min_score[0] = np.percentile(train_pdiffs['ok'].abs(), self.hparams.min_score_ok_percent)
        print(f'Max ok score ({self.hparams.min_score_ok_percent} %): {self.min_score}')
        if self.show:
            _show_features_and_diffs(train_features, train_pdiffs)

    def forward(self, batch_img):
        batch_feature = self.extract_ori_feature(batch_img)
        amap = self.forward_with_feature(batch_feature)
        return amap

    def forward_with_feature(self, batch_feature):
        batch_feature = batch_feature.permute(0, 2, 3, 1)
        n, h, w, c = batch_feature.shape
        batch_feature = batch_feature.reshape(-1, c)
        batch_feature = self._norm_feature(batch_feature)
        batch_rec_diff = self.feature_reconstructer.compute_diff(batch_feature)
        pred_diff = self.feature_diffpredictor.compute_diff(batch_feature, batch_rec_diff)
        pred_diff = pred_diff.reshape(n, h, w)
        pred_diff = 2 * (torch.sigmoid(torch.relu(pred_diff.abs() - self.min_score)) - 0.5)
        return pred_diff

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

    def predict_amap(self, x):
        x = x.to(self.device)
        amap = self.forward(x).cpu().numpy()
        return amap

    def predict(self, x, image_sizes=None, rle_tfm=None,
                score_thresh=0.05, area_thresh=0,
                border_coef=1.618, border_ratio=0.05, to_objdet_info=False):
        '''
        x (torch.tensor (n, c, h, w)): input image

        img_sizes: List[Tuple(int, int, int)]: list of real image's size
        score_thresh (float): score threshold
        border_coef (float): Image boundary weakening factor, 1.618 means significant weakening,
                                 1.0 means no weakening
        border_ratio (0.05): border_size / image_size
        to_objdet_info (bool): output ObjDetectionLabelInfoList is out_objdet_info is true for speedup

        out:
            AnomalyLabelInfoList if to_objdet_info is False
            ObjDetectionLabelInfoList if to_objdet_info is True
        '''
        x = x.to(self.device)
        input_size = x.shape[-2:]
        amap = self.forward(x).cpu().numpy()
        if to_objdet_info:
            infos = UFAD.box_post_process(amap, score_thresh=score_thresh, area_thresh=area_thresh,
                                          input_size=input_size, image_sizes=image_sizes, box_tfm=rle_tfm,
                                          border_coef=border_coef, border_ratio=border_ratio)
        else:
            infos = UFAD.rle_post_process(amap, score_thresh=score_thresh, area_thresh=area_thresh,
                                          input_size=input_size, image_sizes=image_sizes, rle_tfm=rle_tfm,
                                          border_coef=border_coef, border_ratio=border_ratio)
        return infos

    @classmethod
    def border_weaken(cls, amap, border_coef, border_ratio):
        # border weaken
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
        return amap

    @classmethod
    def box_post_process(cls, amap, input_size, image_sizes=None, box_tfm=None,
                         score_thresh=0.05, area_thresh=0,
                         border_coef=1.618, border_ratio=0.05):
        '''
        amap (numpy.ndarray NxHxW): model outputs
        input_size (Tuple[int, int]]): (H, W)
        img_sizes: List[Tuple(int, int, int)]: list of real image's size
        box_tfm (Callable): eg:
                        def box_tfm(box, img_size):
                            l,t,r,b = box
                            new_box = (l*2,t*2,r*2,b*2)
                            return new_box
        score_thresh (float):
        border_coef (float): Image boundary weakening factor, 1.618 means significant weakening,
                                 1.0 means no weakening
        border_ratio (0.05): border_size / image_size
        out: ObjDetectionLabelInfoList
        '''
        amap = cls.border_weaken(amap, border_coef, border_ratio)
        w_scale_ratio = input_size[-1] / amap.shape[-1]
        h_scale_ratio = input_size[-2] / amap.shape[-2]

        # to mask
        mask = np.uint8(amap > 0)

        outputs = []
        for idx in range(mask.shape[0]):
            amap_i = amap[idx]
            mask_i = mask[idx]
            image_size = input_size if image_sizes is None else image_sizes[idx]
            num_labels, label, stats, centroids = cv2.connectedComponentsWithStats(mask_i, connectivity=8)
            # split connected area
            boxes, scores = [], []
            for k in range(1, num_labels):
                l_x, l_y, l_w, l_h, l_area = stats[k]
                if l_area < area_thresh:
                    continue
                box = [l_x, l_y, l_x + l_w, l_y + l_h]
                mask_i_k = label == k
                score = (amap_i * mask_i_k).max()
                if score < score_thresh:
                    continue
                box = box_scale(box, w_scale_ratio, h_scale_ratio)
                if box_tfm is not None:
                    box = box_tfm(box, input_size, image_size)
                else:
                    _h_scale_ratio = image_size[0] / input_size[0]
                    _w_scale_ratio = image_size[1] / input_size[1]
                    box = box_scale(box, _w_scale_ratio, _h_scale_ratio)
                boxes.append(box)
                scores.append(score)
            labels = ['bad'] * len(boxes)
            pred_info = {'labels': labels, 'boxes': boxes, 'scores': scores}
            outputs.append(pred_info)
        return ObjDetectionLabelInfoList(outputs).nms()

    @classmethod
    def rle_post_process(cls, amap, input_size, image_sizes=None, rle_tfm=None,
                         score_thresh=0.05, area_thresh=0,
                         border_coef=1.618, border_ratio=0.05):
        '''
        amap (numpy.ndarray NxHxW): model outputs
        input_size (Tuple[int, int]]): (H, W)
        img_sizes: List[Tuple(int, int, int)]: list of real image's size
        rle_tfm (Callable): eg:
                        def rle_tfm(rle, img_size):
                            new_rle = rle_scale(rle, 2, 2)
                            return new_rle
        score_thresh (float):
        border_coef (float): Image boundary weakening factor, 1.618 means significant weakening,
                                 1.0 means no weakening
        border_ratio (0.05): border_size / image_size
        out: AnomalyLabelInfoList
        '''
        amap = cls.border_weaken(amap, border_coef, border_ratio)
        w_scale_ratio = input_size[-1] / amap.shape[-1]
        h_scale_ratio = input_size[-2] / amap.shape[-2]

        # to mask
        mask = np.uint8(amap > 0)

        outputs = []
        for idx in range(mask.shape[0]):
            amap_i = amap[idx]
            mask_i = mask[idx]
            image_size = input_size if image_sizes is None else image_sizes[idx]
            # split connected area
            num_labels, label, stats, centroids = cv2.connectedComponentsWithStats(mask_i, connectivity=8)
            regions, scores = [], []
            for k in range(1, num_labels):
                l_x, l_y, l_w, l_h, l_area = stats[k]
                if l_area < area_thresh:
                    continue
                mask_i_k = label == k
                score = (amap_i * mask_i_k).max()
                if score < score_thresh:
                    continue
                rle = mask_to_rle(mask_i_k)
                if len(rle) > 0:
                    rle = rle_scale(rle, w_scale_ratio, h_scale_ratio)
                    if rle_tfm is not None:
                        rle = rle_tfm(rle, input_size, image_size)
                    else:
                        _h_scale_ratio = image_size[0] / input_size[0]
                        _w_scale_ratio = image_size[1] / input_size[1]
                        rle = rle_scale(rle, _w_scale_ratio, _h_scale_ratio)
                    regions.append(rle)
                    scores.append(score)
            labels = ['bad'] * len(regions)
            pred_info = {'labels': labels, 'regions': regions, 'scores': scores}
            outputs.append(pred_info)
        return AnomalyLabelInfoList(outputs)

    def _predict_dataloader(self, dataloader: DataLoader, **kwargs) -> List[Dict]:
        outputs = []
        for images, infos in auto.tqdm(dataloader):
            images = images.to(self.device)
            outs = self.predict(images, [info.image_size for info in infos], **kwargs)
            outputs += outs
        return outputs

    def predict_dataset(self, dataset, bs=1, num_workers=0, rle_tfm=None,
                        score_thresh=0.05, border_coef=1.618, border_ratio=0.05, area_thresh=0):
        '''
        dataset (AnomalyDataset)
        rle_tfm (Callable): eg:
                        def rle_tfm(rle, img_size):
                            new_rle = rle_scale(rle, 2, 2)
                            return new_rle
        score_thresh (float):
        border_coef (float): Image boundary weakening factor, 1.618 means significant weakening,
                                 1.0 means no weakening
        border_ratio (0.05): border_size / image_size

        out: dataset
        '''
        dataset.clean_predict_infos()
        tmp_dataset = deepcopy(dataset)
        for info in tmp_dataset.infos:
            info.split_type = "val"
        dm = tmp_dataset.to_data_module(bs, num_workers=num_workers)
        predict_outputs = self._predict_dataloader(dm.val_dataloader(), rle_tfm=rle_tfm,
                                                   score_thresh=score_thresh, border_coef=border_coef,
                                                   border_ratio=border_ratio,
                                                   area_thresh=area_thresh)
        for i in range(len(dataset.infos)):
            info = dataset.infos[i]
            pred_info = predict_outputs[i]
            dataset.infos[i] = info + pred_info
        return dataset

    def load_state_dict(self, state_dict, strict: bool = True):
        super().load_state_dict(state_dict, strict=False)

    def state_dict(self, *args, destination=None, prefix='', keep_vars=False):
        feature_extractor = self.feature_extractor
        self.feature_extractor = None
        state_dict = super().state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)
        self.feature_extractor = feature_extractor
        return state_dict


class _CustomFitLoop(FitLoop):
    def run(self):
        self.trainer.lightning_module._fit_loop()


class FeatureReconstructer(nn.Module):
    def __init__(self, in_channels, dropout_rate=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_channels, in_channels // 2),
                                 nn.BatchNorm1d(in_channels // 2),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels // 2, in_channels // 4),
                                 nn.BatchNorm1d(in_channels // 4),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels // 4, in_channels // 8),
                                 nn.BatchNorm1d(in_channels // 8),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels // 8, in_channels // 4),
                                 nn.BatchNorm1d(in_channels // 4),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels // 4, in_channels // 2),
                                 nn.BatchNorm1d(in_channels // 2),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels // 2, in_channels),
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
                    for idxs in auto.tqdm(sampler, leave=False):
                        batch_feature = _features[idxs]
                        diff = self.compute_diff(batch_feature.to(device)).cpu()
                        diffs.append(diff)
                diffs = torch.cat(diffs)
                rec_diffs[key] = diffs
            else:
                rec_diffs[key] = torch.zeros(0)
        return rec_diffs

    def fit(self, optimizer, device, train_features, max_steps, batch_size, noise_std,
            early_stop_patience_steps):
        train_batch_sampler = BatchSampler(RandomSampler(train_features['ok']),
                                           batch_size, drop_last=True)
        early_stop = _EarlyStop(early_stop_patience_steps)
        with auto.tqdm(range(max_steps), desc='FeatureReconstructer') as t_bar:
            for _ in t_bar:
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
                smooth_loss, need_stop = early_stop.update(loss)
                t_bar.set_postfix_str(f'train_loss: {smooth_loss:.6f}')
                t_bar.update()
                if need_stop:
                    break


class FeatureDiffPredictor(nn.Module):
    def __init__(self, in_channels, dropout_rate=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_channels, in_channels // 16),
                                 nn.BatchNorm1d(in_channels // 16),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels // 16, in_channels // 32),
                                 nn.ReLU(),
                                 nn.Dropout(dropout_rate),
                                 nn.Linear(in_channels // 32, 1),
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
                    for idxs in auto.tqdm(sampler, leave=False):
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
            max_steps, batch_size, noise_std, early_stop_patience_steps):
        train_ok_batch_sampler = BatchSampler(RandomSampler(train_features['ok']),
                                              batch_size, drop_last=True)


        early_stop = _EarlyStop(early_stop_patience_steps)
        with auto.tqdm(range(max_steps), desc='FeatureDiffPredictor') as t_bar:
            for _ in t_bar:
                ok_idxs = next(iter(train_ok_batch_sampler))
                batch_ok_feature = train_features['ok'][ok_idxs].to(device)
                batch_ok_diff = train_diffs['ok'][ok_idxs].to(device)
                batch_feature = batch_ok_feature
                batch_diff = batch_ok_diff
                feature_noise = torch.randn_like(batch_feature) * noise_std
                batch_feature = batch_feature + feature_noise
                batch_feature.clamp_(-1.0, 1.0)
                optimizer.zero_grad()
                loss = self.compute_loss(batch_feature, batch_diff)
                loss.backward()
                optimizer.step()
                smooth_loss, need_stop = early_stop.update(loss)
                t_bar.set_postfix_str(f'train_loss: {smooth_loss:.6f}')
                t_bar.update()
                if need_stop:
                    break


class _EarlyStop:
    def __init__(self, patience_steps=4000, loss_smooth_step=20, loss_reduce_min_delta=1e-3):
        self.patience_steps = patience_steps
        self.loss_smooth_step = loss_smooth_step
        self.loss_reduce_min_delta = loss_reduce_min_delta
        self.loss_history = []
        self.min_loss = 1e3
        self.loss_not_reduce_steps = 0

    def update(self, loss):
        self.loss_history.append(loss)
        if len(self.loss_history) > self.loss_smooth_step:
            self.loss_history.pop(0)
        smooth_loss = sum(self.loss_history) / len(self.loss_history)
        self.loss_not_reduce_steps += 1
        if smooth_loss < (self.min_loss - self.loss_reduce_min_delta):
            self.loss_not_reduce_steps = 0
            self.min_loss = smooth_loss
        need_stop = self.loss_not_reduce_steps > self.patience_steps
        return smooth_loss, need_stop
