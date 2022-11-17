import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pyjvl.core.model import GeneralModel
from pyjvl.core.utilities import *
from pyjvl.core.registry import Registry
from .backbones import ANOMALY_FEATURE_BACKBONES


class MLPLike:
    def __init__(self, model):
        self.weight_list = []
        self.bias_list = []
        self.act_list = []
        self.flow = []
        self.type_list = [i.__class__.__name__ for i in model.net]
        for i in range(len(self.type_list)):
            if i != len(self.type_list) - 1 and self.type_list[i] == 'Linear' and self.type_list[
                i + 1] == 'BatchNorm1d':
                self.flow.append((len(self.weight_list), 'Linner'))
                l = model.net[i]
                bn = model.net[i + 1]
                weight = (l.weight.T / torch.sqrt(bn.running_var + bn.eps) * bn.weight).T
                bias = ((l.bias - bn.running_mean) / torch.sqrt(bn.running_var + bn.eps) * bn.weight + bn.bias)
                self.weight_list.append(weight)
                self.bias_list.append(bias)
            if self.type_list[i] == 'Linear' and self.type_list[i + 1] != 'BatchNorm1d':
                self.flow.append((len(self.weight_list), 'Linner'))
                l = model.net[i]
                weight = l.weight
                bias = l.bias
                self.weight_list.append(weight)
                self.bias_list.append(bias)
            if self.type_list[i] in ['ReLU', 'Tanh']:
                self.flow.append((len(self.act_list), 'Act'))
                self.act_list.append(model.net[i])
        if next(model.parameters()).device.type == 'cuda':
            self.cuda()

    def cuda(self):
        device = 'cuda'
        self.weight_list = [i.to(device) for i in self.weight_list]
        self.bias_list = [i.to(device) for i in self.bias_list]

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        for i in self.flow:
            if i[1] == 'Linner':
                weight = self.weight_list[i[0]]
                bias = self.bias_list[i[0]]
                x = (weight @ x.T).T + bias
            if i[1] == 'Act':
                act = self.act_list[i[0]]
                x = act(x)
        return x


class MLPMergeModel(nn.Module):
    '''
    多MLP并行
    每个MLP的结构必须一样
    MLP模型数量必须等于batch_size
    '''

    def __init__(self, model_list):
        super().__init__()
        self.flow = []
        self.model_list = nn.ModuleList()
        self.act_list = []
        self.l = len(model_list[0].weight_list)
        self.g = len(model_list)
        self.flow = model_list[0].flow
        self.merge(model_list)

    def merge(self, model_list):
        for i in range(self.l):
            shape = model_list[0].weight_list[i].shape
            c_out, c_in = shape

            conv = nn.Conv2d(c_in * self.g, c_out * self.g, kernel_size=(1, 1), groups=self.g)
            conv.weight = nn.Parameter(
                torch.cat([model.weight_list[i] for model in model_list], dim=0)[:, :, None, None])
            conv.bias = nn.Parameter(torch.cat([model.bias_list[i] for model in model_list], dim=0))
            self.model_list.append(conv)
            self.act_list.append(model_list[0].act_list[i])

    def forward(self, x):
        for i in self.flow:
            if i[1] == 'Linner':
                x = self.model_list[i[0]](x)
            if i[1] == 'Act':
                x = self.act_list[i[0]](x)
        return x

    def fr_compute_diff(self, x, h, w):
        rec_x = self.forward(x)
        diff = (rec_x - x).abs()
        diff = diff.reshape(self.g, -1, h, w)
        diff = diff.norm(dim=1)
        return diff

    def fd_compute_diff(self, x, rec_x_diff, h, w):
        pred_x_diff = self.forward(x)
        diff = pred_x_diff - rec_x_diff
        return diff


class UfadMergeInfrenceModel(nn.Module):
    def __init__(self, model_list):
        super().__init__()
        self.hparams = model_list[0].hparams
        self.device = next(model_list[0].parameters()).device.type
        self.model_list = model_list
        if model_list is not None:
            self.build_model()
        for p in self.parameters():
            p.requires_grad = False

    def build_model(self):
        p = self.hparams
        self.feature_extractor = self.model_list[0].feature_extractor
        self.feature_channels = self.model_list[0].feature_channels
        self.feature_reconstructer_list = [MLPLike(model.feature_reconstructer) for model in self.model_list]
        self.feature_diffpredictor_list = [MLPLike(model.feature_diffpredictor) for model in self.model_list]
        self.feature_reconstructer = MLPMergeModel(self.feature_reconstructer_list)
        self.feature_diffpredictor = MLPMergeModel(self.feature_diffpredictor_list)
        self.feature_mean = torch.cat([model.feature_mean[None, :, None, None] for model in self.model_list], dim=0)
        self.feature_std = torch.cat([model.feature_std[None, :, None, None] for model in self.model_list], dim=0)
        self.min_score = torch.cat([model.min_score[None, :] for model in self.model_list], dim=0)
        self.model_list = None
        self.feature_reconstructer_list = None
        self.feature_diffpredictor_list = None
        self.feature_extractor.to(self.device)
        self.feature_reconstructer.to(self.device)
        self.feature_diffpredictor.to(self.device)

    def _feature_mapping(self, batch_feature, batch_target, img_shape):
        ''' feature mapping to good/bad/ignore
        '''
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

    def extract_ori_feature(self, x):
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

    def _norm_feature(self, feature):
        return torch.tanh((feature - self.feature_mean) / self.feature_std)

    def forward_with_feature(self, batch_feature):
        n, c, h, w = batch_feature.shape
        batch_feature = self._norm_feature(batch_feature)
        batch_feature = batch_feature.reshape(1, n * c, h, w)
        batch_rec_diff = self.feature_reconstructer.fr_compute_diff(batch_feature, h, w)
        pred_diff = self.feature_diffpredictor.fd_compute_diff(batch_feature, batch_rec_diff, h, w)
        pred_diff = 2 * (torch.sigmoid(torch.relu(pred_diff.abs() - self.min_score[:, :, None])) - 0.5)
        return pred_diff

    def forward(self, x):
        batch_feature = self.extract_ori_feature(x)
        amaps = self.forward_with_feature(batch_feature)
        return amaps

    def predict_amap(self, x):
        x = x.to(self.device)
        amaps = self(x)
        amaps = torch.chunk(amaps[0], amaps.shape[1], 0)
        amaps = [amap.cpu().numpy() for amap in amaps]
        return amaps