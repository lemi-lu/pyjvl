'''
Copyright (C) 2022 JABIL

'''
import time
from copy import deepcopy
from sklearn.metrics import roc_auc_score
from torch.optim.lr_scheduler import CyclicLR
from typing import Any, List, Dict
from torch.utils.data import DataLoader
from pyjvl.core.data import DatasetInfo, ObjDetectionLabelInfoList, AnomalyLabelInfoList
from torchvision import transforms
from pyjvl.core.utilities import *
from pyjvl.core.model import GeneralModel
from .modules.model import *
from .modules.utils import *
import itertools
from pyjvl.core.registry import Registry
from tqdm import auto
from torch.nn import functional as F
from typing import Any, Callable, cast, Dict, Optional, Union

_DEVICE = Union[torch.device, str, int]
_MAP_LOCATION_TYPE = Optional[Union[_DEVICE, Callable[[_DEVICE], _DEVICE], Dict[_DEVICE, _DEVICE]]]


class EfficientAD(GeneralModel):
    def __init__(self,
                 data_info: DatasetInfo = None,
                 learning_rate: float = 1e-4,
                 hard_loss: bool = True,
                 optimizer: str = "AdamW",
                 mode='combined',
                 scale='small',
                 use_local_code=True,
                 lr_scheduler=None,
                 **kwargs) -> None:
        '''
        hard_loss: bool, to limit the StudentNet's losses to the most relevant parts of the image for backward.
        mode: one of ['combined', 'global', 'local']
        scale: model size, one of ['large', 'small']
        use_local_code: Valid only when mode in ['combined', 'global']
        '''
        super().__init__()
        self.hparams.update({
            'data_info': data_info,
            'learning_rate': learning_rate,
            'lr_scheduler': lr_scheduler,
            'optimizer': optimizer,
            'hard_loss': hard_loss,
            'scale': scale,
            'mode': mode,
            'use_local_code': use_local_code,
        })

        # !!! 转成的runtime onnx，不会做Normalize。需要外部实现
        self.tfm_norm = transforms.Compose([
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        ])

        if scale == 'large':
            self.out_c = 768
        else:
            self.out_c = 120
        # for store max_score during validation
        self.score_lst = []
        self.score_lst_local = []
        self.score_lst_global = []
        self.target_lst = []

        self.auroc = 0
        self.best_auroc = 0
        self.dataloader = None
        self.build_model(map_location=kwargs.get("map_location", None))

    def build_model(self, map_location=None):
        assert self.hparams['scale'] in ['large', 'small']
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if self.hparams['scale'] == 'large':
            model_path = os.path.join(current_dir, 'modules', 'Teacher_M.pth')
        else:
            model_path = os.path.join(current_dir, 'modules', 'Teacher_S.pth')
        self.teacher = TSNet(out_c=self.out_c, act='ReLU', norm='none', scale=self.hparams['scale'], fix=True)
        if map_location is None:
            map_location = cast(_MAP_LOCATION_TYPE, lambda storage, loc: storage)
        self.teacher.load_state_dict(torch.load(model_path, map_location=map_location))

        # 'combined': student_local + student_global + autoencoder;
        # 'local': student_local
        # 'global': student_global + autoencoder
        if self.hparams['mode'] in ['combined', 'local']:
            self.student_local = TSNet(out_c=self.out_c, act='GeLU', scale='large', norm='LayerNorm')
        if self.hparams['mode'] in ['combined', 'global']:
            self.student_global = TSNet(out_c=self.out_c, act='GeLU', scale='large', norm='LayerNorm')
            if self.hparams['use_local_code']:
                self.autoencoder = AutoEncoderLocal(out_c=self.out_c, act='GeLU', norm='None')
            else:
                self.autoencoder = AutoEncoder(out_c=self.out_c, act='GeLU', norm='None')

        if self.hparams['mode'] == 'combined':
            # 分位数
            self.register_buffer('qast', torch.zeros(1))
            self.register_buffer('qbst', torch.zeros(1))
            self.register_buffer('qaae', torch.zeros(1))
            self.register_buffer('qbae', torch.zeros(1))
        self.register_buffer('best_threshold', torch.zeros(1))
        self.register_buffer('teacher_mean_sum', torch.zeros(1, self.out_c, 1, 1))
        self.register_buffer('teacher_std_sum', torch.zeros(1, self.out_c, 1, 1))

    def forward(self, img, target=None):
        DST = None
        DSA = None
        DAE = None
        img_global = None
        if self.hparams['mode'] in ['combined', 'global']:
            img_global = F.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False)
        # teacher, not need to train
        with torch.no_grad():
            if self.hparams['mode'] in ['combined', 'global']:
                feature_t_g = self.teacher(img_global)
                feature_t_g = (feature_t_g - self.teacher_mean_sum) / self.teacher_std_sum
            if self.hparams['mode'] in ['combined', 'local']:
                feature_t_l = self.teacher(img)
                feature_t_l = (feature_t_l - self.teacher_mean_sum) / self.teacher_std_sum

        if self.hparams['mode'] in ['combined', 'global']:
            if self.hparams['use_local_code']:
                feature_ae = self.autoencoder(feature_t_g)
            else:
                feature_ae = self.autoencoder(img_global)
            feature_s_g = self.student_global(img_global)
            DSA = torch.pow((feature_s_g - feature_ae), 2) # DSA: Data for STAE
            DAE = torch.pow((feature_t_g - feature_ae), 2)

        if self.hparams['mode'] in ['combined', 'local']:
            feature_s_l = self.student_local(img)
            DST = torch.pow((feature_t_l - feature_s_l), 2)
        if target is not None:
            return DST, DSA, DAE
        else:
            ''' predict_amap '''
            raw_amap = None
            if self.hparams['mode'] == 'combined':
                DST = torch.mean(DST, dim=1, keepdim=True)
                DSA = torch.mean(DSA, dim=1, keepdim=True)
                DST = F.interpolate(DST, size=(256, 256), mode='bilinear', align_corners=False)
                DSA = F.interpolate(DSA, size=(256, 256), mode='bilinear', align_corners=False)

                MST = 0.1 * (DST - self.qast) / (self.qbst - self.qast)
                MSA = 0.1 * (DSA - self.qaae) / (self.qbae - self.qaae)
                raw_amap = MST / 2 + MSA / 2
            elif self.hparams['mode'] == 'local':
                DST = torch.mean(DST, dim=1, keepdim=True)
                raw_amap = F.interpolate(DST, size=(256, 256), mode='bilinear', align_corners=False)
            elif self.hparams['mode'] == 'global':
                DSA = torch.mean(DSA, dim=1, keepdim=True)
                raw_amap = F.interpolate(DSA, size=(256, 256), mode='bilinear', align_corners=False)
            amap = 2 * torch.sigmoid(raw_amap) - 1
            return amap

    def forward_bak(self, img_global, img_local):
        DST = None
        DSA = None
        DAE = None
        with torch.no_grad():
            if self.hparams['mode'] in ['combined', 'global']:
                t_feature = self.teacher(img_global)
                t_feature = (t_feature - self.teacher_mean_sum) / self.teacher_std_sum
            if self.hparams['mode'] in ['combined', 'local']:
                t_feature_local = self.teacher(img_local)
                t_feature_local = (t_feature_local - self.teacher_mean_sum) / self.teacher_std_sum

        if self.hparams['mode'] in ['combined', 'global']:
            if self.hparams['use_local_code']:
                a_feature = self.autoencoder(t_feature)
            else:
                a_feature = self.autoencoder(img_global)
            s_feature = self.student_global(img_global)
            DSA = torch.pow((s_feature - a_feature), 2)
            DAE = torch.pow((t_feature - a_feature), 2)

        if self.hparams['mode'] in ['combined', 'local']:
            s_feature_local = self.student_local(img_local)
            DST = torch.pow((t_feature_local - s_feature_local), 2)
        return DST, DSA, DAE

    def setup(self, stage):
        if torch.cuda.is_available():
            teacher_mean_sum = torch.zeros(self.out_c).cuda()
            teacher_std_sum = torch.zeros(self.out_c).cuda()
            self.teacher = self.teacher.cuda()
        else:
            teacher_mean_sum = torch.zeros(self.out_c)
            teacher_std_sum = torch.zeros(self.out_c)
        self.dataloader = self.trainer.datamodule.train_dataloader()
        count = 0
        for batch in tqdm(self.dataloader, desc='init teacher network'):
            img, infos = batch
            if torch.cuda.is_available():
                img = img.cuda()
            img = self.tfm_norm(img)
            img_global = F.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False)
            with torch.no_grad():
                feature = self.teacher(img_global)
            mean = feature.mean(dim=(0, 2, 3))
            std = feature.std(dim=(0, 2, 3))
            teacher_mean_sum = teacher_mean_sum + mean
            teacher_std_sum = teacher_std_sum + std
            count += 1
        self.teacher_mean_sum = (teacher_mean_sum / count)[None, :, None, None]
        self.teacher_std_sum = (teacher_std_sum / count)[None, :, None, None]

    def training_step(self, batch, batch_idx):
        img, info = batch
        img = self.tfm_norm(img)
        DST, DSA, DAE = self.forward(img, info)
        loss_ST = 0
        loss_AE = 0
        loss_SA = 0
        if self.hparams['mode'] in ['combined', 'local']:
            if self.hparams['hard_loss']:
                mask = get_precent_mask(DST).cuda()
                DST = DST * mask
                loss_ST = torch.mean(DST)
            else:
                loss_ST = torch.mean(DST)
        if self.hparams['mode'] in ['combined', 'global']:
            loss_SA = torch.mean(DSA)
            loss_AE = torch.mean(DAE)

        loss = loss_ST + loss_AE + loss_SA
        if self.hparams['mode'] == 'combined':
            self.log('loss_ST', loss_ST.item(), prog_bar=True, on_step=True, on_epoch=False)
            self.log('loss_SA', loss_SA.item(), prog_bar=True, on_step=True, on_epoch=False)
            self.log('loss_AE', loss_AE.item(), prog_bar=True, on_step=True, on_epoch=False)
        elif self.hparams['mode'] == 'local':
            self.log('loss_ST', loss_ST.item(), prog_bar=True, on_step=True, on_epoch=False)
        elif self.hparams['mode'] == 'global':
            self.log('loss_SA', loss_SA.item(), prog_bar=True, on_step=True, on_epoch=False)
            self.log('loss_AE', loss_AE.item(), prog_bar=True, on_step=True, on_epoch=False)
        return {"loss": loss}

    def on_validation_start(self):
        if self.hparams['mode'] == 'combined':
            DST_list = []
            DSA_list = []
            len_t = min(60, len(self.dataloader))
            dataloader_iter = iter(self.dataloader)
            for _ in tqdm(range(0, len_t), desc='calc quantile', leave=False):
                batch = next(dataloader_iter)
                img, infos = batch
                if self.device.type == 'cuda':
                    img = img.cuda()
                img = self.tfm_norm(img)
                img_global = F.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False)
                img_local = img
                with torch.no_grad():
                    feature_s_g = self.student_global(img_global)

                    if self.hparams['use_local_code']:
                        feature_t_g = self.teacher(img_global)
                        feature_t_g = (feature_t_g - self.teacher_mean_sum) / self.teacher_std_sum
                        feature_ae = self.autoencoder(feature_t_g)
                    else:
                        feature_ae = self.autoencoder(img_global)
                    feature_s_l = self.student_local(img_local)
                    feature_t_l = self.teacher(img_local)
                    feature_t_l = (feature_t_l - self.teacher_mean_sum) / self.teacher_std_sum
                DST = torch.mean(torch.pow(feature_t_l - feature_s_l, 2), dim=1)[:, None, ...]
                DSA = torch.mean(torch.pow(feature_s_g - feature_ae, 2), dim=1)[:, None, ...]
                DST = F.interpolate(DST, size=(256, 256), mode='bilinear', align_corners=False)
                DSA = F.interpolate(DSA, size=(256, 256), mode='bilinear', align_corners=False)
                DST_list.append(DST)
                DSA_list.append(DSA)
            DST_Tensor = torch.cat(DST_list, dim=1)
            DSA_Tenor = torch.cat(DSA_list, dim=1)
            self.qast = torch.quantile(DST_Tensor.view(-1), 0.9, dim=0, keepdim=True)
            self.qbst = torch.quantile(DST_Tensor.view(-1), 0.995, dim=0, keepdim=True)
            self.qaae = torch.quantile(DSA_Tenor.view(-1), 0.9, dim=0, keepdim=True)
            self.qbae = torch.quantile(DSA_Tenor.view(-1), 0.995, dim=0, keepdim=True)

    def validation_step(self, batch, batch_idx):
        if self.trainer.current_epoch == 0:
            self.target_lst = []
            self.score_lst = []
            self.score_lst_local = []
            self.score_lst_global = []
            img, infos = batch
            if self.device.type == 'cuda':
                img = img.cuda()
            img = self.tfm_norm(img)
            img_global = F.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False)
            img_local = img
            with torch.no_grad():
                if self.hparams['mode'] in ['combined', 'global']:
                    feature_s_g = self.student_global(img_global)
                    if self.hparams['use_local_code']:
                        feature_t_g = self.teacher(img_global)
                        feature_t_g = (feature_t_g - self.teacher_mean_sum) / self.teacher_std_sum
                        feature_ae = self.autoencoder(feature_t_g)
                    else:
                        feature_ae = self.autoencoder(img_global)
                if self.hparams['mode'] in ['combined', 'local']:
                    feature_s_l = self.student_local(img_local)
                    feature_t_l = self.teacher(img_local)
                    feature_t_l = (feature_t_l - self.teacher_mean_sum) / self.teacher_std_sum
        else:
            img, infos = batch
            if self.device.type == 'cuda':
                img = img.cuda()
            img = self.tfm_norm(img)
            if self.hparams['mode'] == 'combined':
                img_global = F.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False)
                img_local = img

                with torch.no_grad():
                    feature_s_g = self.student_global(img_global)
                    if self.hparams['use_local_code']:
                        feature_t_g = self.teacher(img_global)
                        feature_t_g = (feature_t_g - self.teacher_mean_sum) / self.teacher_std_sum
                        feature_ae = self.autoencoder(feature_t_g)
                    else:
                        feature_ae = self.autoencoder(img_global)
                    feature_s_l = self.student_local(img_local)
                    feature_t_l = self.teacher(img_local)
                    feature_t_l = (feature_t_l - self.teacher_mean_sum) / self.teacher_std_sum

                DST = torch.mean(torch.pow(feature_t_l - feature_s_l, 2), dim=1, keepdim=True)
                DSA = torch.mean(torch.pow(feature_s_g - feature_ae, 2), dim=1, keepdim=True)
                DST = F.interpolate(DST, size=(256, 256), mode='bilinear', align_corners=False)
                DSA = F.interpolate(DSA, size=(256, 256), mode='bilinear', align_corners=False)

                MST = 0.1 * (DST - self.qast) / (self.qbst - self.qast)
                MSA = 0.1 * (DSA - self.qaae) / (self.qbae - self.qaae)
                M_map = MST / 2 + MSA / 2
                M_map = M_map.reshape(M_map.shape[0], -1)
                max_score, _ = torch.max(M_map, dim=1)
                max_score = max_score.tolist()
                self.score_lst = self.score_lst + max_score

                max_score_local, _ = torch.max(MST.reshape(MST.shape[0], -1), dim=1)
                max_score_local = max_score_local.tolist()
                self.score_lst_local = self.score_lst_local + max_score_local

                max_score_global, _ = torch.max(MSA.reshape(MSA.shape[0], -1), dim=1)
                max_score_global = max_score_global.tolist()
                self.score_lst_global = self.score_lst_global + max_score_global

            elif self.hparams['mode'] == 'local':
                img_local = img
                with torch.no_grad():
                    feature_s_l = self.student_local(img_local)
                    feature_t_l = self.teacher(img_local)
                    feature_t_l = (feature_t_l - self.teacher_mean_sum) / self.teacher_std_sum
                DST = torch.mean(torch.pow(feature_t_l - feature_s_l, 2), dim=1, keepdim=True)
                DST = F.interpolate(DST, size=(256, 256), mode='bilinear', align_corners=False)
                M_map = DST.reshape(DST.shape[0], -1)
                max_score, _ = torch.max(M_map, dim=1)
                max_score = max_score.tolist()
                self.score_lst = self.score_lst + max_score
            elif self.hparams['mode'] == 'global':
                img_global = F.interpolate(img, size=(256, 256), mode='bilinear', align_corners=False)
                with torch.no_grad():
                    feature_s_g = self.student_global(img_global)

                    if self.hparams['use_local_code']:
                        feature_t_g = self.teacher(img_global)
                        feature_t_g = (feature_t_g - self.teacher_mean_sum) / self.teacher_std_sum
                        feature_ae = self.autoencoder(feature_t_g)
                    else:
                        feature_ae = self.autoencoder(img_global)
                DSA = torch.mean(torch.pow(feature_s_g - feature_ae, 2), dim=1, keepdim=True)
                DSA = F.interpolate(DSA, size=(256, 256), mode='bilinear', align_corners=False)
                M_map = DSA.reshape(DSA.shape[0], -1)
                max_score, _ = torch.max(M_map, dim=1)
                max_score = torch.nan_to_num(max_score, nan=0)
                max_score = max_score.tolist()
                self.score_lst = self.score_lst + max_score
            else:
                pass

            for info in infos:
                if len(info['labels']) == 0:
                    self.target_lst.append(0)
                else:
                    self.target_lst.append(1)

    def validation_epoch_end(self, outputs):
        t_sum = np.sum(np.array(self.target_lst))
        if t_sum != 0 and t_sum != len(self.target_lst):
            AUROC = roc_auc_score(self.target_lst, self.score_lst)
            self.auroc = AUROC
            if AUROC >= self.best_auroc:
                self.best_auroc = self.auroc

            best_threshold, best_f1_score, best_accuracy, best_recall = find_best_threshold(np.array(self.target_lst),
                                                                                            np.array(self.score_lst))
            if self.hparams['mode'] == 'combined':
                AUROC_local = roc_auc_score(self.target_lst, self.score_lst_local)
                AUROC_global = roc_auc_score(self.target_lst, self.score_lst_global)
                self.log('AUROC_local', AUROC_local, on_epoch=True, prog_bar=True)
                self.log('AUROC_global', AUROC_global, on_epoch=True, prog_bar=True)
            self.best_threshold = torch.Tensor([best_threshold])
            self.log('AUROC', AUROC, on_epoch=True, prog_bar=True)
            self.log('threshold', best_threshold, on_epoch=True, prog_bar=True)
            self.log('f1', best_f1_score, on_epoch=True, prog_bar=True)
            self.log('accuracy', best_accuracy, on_epoch=True, prog_bar=True)
            self.log('recall', best_recall, on_epoch=True, prog_bar=True)
            # clear list at the end of one epoch
            self.target_lst = []
            self.score_lst = []
            self.score_lst_local = []
            self.score_lst_global = []

    def configure_optimizers(self):
        if self.hparams['mode'] == 'combined':
            model_chain = itertools.chain(self.autoencoder.parameters(), self.student_local.parameters(),
                                          self.student_global.parameters())
        elif self.hparams['mode'] == 'local':
            model_chain = self.student_local.parameters()
        else:
            model_chain = itertools.chain(self.autoencoder.parameters(), self.student_global.parameters())
        # 定义优化器和调度器
        if self.hparams['optimizer'] == 'Adam':
            optimizer = torch.optim.Adam(model_chain, lr=self.hparams['learning_rate'], weight_decay=1e-5)
        elif self.hparams['optimizer'] == 'AdamW':
            optimizer = torch.optim.AdamW(model_chain, lr=self.hparams['learning_rate'], weight_decay=1e-5)
        else:
            optimizer = torch.optim.SGD(model_chain, momentum=0.9,
                                        lr=self.hparams['learning_rate'],
                                        weight_decay=1e-5)

        if self.hparams['lr_scheduler'] == 'CyclicLR':
            scheduler = CyclicLR(optimizer, base_lr=1e-5, max_lr=1e-2, step_size_up=100)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        else:
            return optimizer

    @classmethod
    def box_post_process(cls, amap, input_size, image_sizes=None, box_tfm=None,
                         score_thresh=0.05, area_thresh=0, ):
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
        w_scale_ratio = input_size[-1] / amap.shape[-1]
        h_scale_ratio = input_size[-2] / amap.shape[-2]

        # to mask
        mask = np.uint8(amap > score_thresh)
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
                # if score < score_thresh:
                #     continue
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
                         score_thresh=0.05, area_thresh=0):
        '''
        amap (numpy.ndarray NxHxW): model outputs
        input_size (Tuple[int, int]]): (H, W)
        img_sizes: List[Tuple(int, int, int)]: list of real image's size
        rle_tfm (Callable): eg:
                        def rle_tfm(rle, img_size):
                            new_rle = rle_scale(rle, 2, 2)
                            return new_rle
        score_thresh (float):
        area_thresh (float):
        out: AnomalyLabelInfoList
        '''
        w_scale_ratio = input_size[-1] / amap.shape[-1]
        h_scale_ratio = input_size[-2] / amap.shape[-2]
        mask = np.uint8(amap > score_thresh)
        outputs = []
        for idx in range(mask.shape[0]):
            amap_i = amap[idx]
            mask_i = mask[idx]
            image_size = input_size if image_sizes is None else image_sizes[idx]
            num_labels, label, stats, centroids = cv2.connectedComponentsWithStats(mask_i, connectivity=8)
            regions, scores = [], []
            for k in range(1, num_labels):
                l_x, l_y, l_w, l_h, l_area = stats[k]
                if l_area < area_thresh:
                    continue
                mask_i_k = label == k
                score = (amap_i * mask_i_k).max()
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

    def predict_amap(self, img):
        img = img.to(self.device)
        amap = self.forward(img, None)
        amap = amap.cpu().numpy()[:, 0, :, :]
        return amap

    def predict_amp_bak(self, img):
        x = x.to(self.device)
        amap = None
        if self.hparams['mode'] == 'combined':
            x_global = torch.nn.functional.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)
            with torch.no_grad():
                s_global_feature = self.student_global(x_global)

                if self.hparams['use_local_code']:
                    t_feature = self.teacher(x_global)
                    t_feature = (t_feature - self.teacher_mean_sum) / self.teacher_std_sum
                    e_global_feature = self.autoencoder(t_feature)
                else:
                    e_global_feature = self.autoencoder(x_global)
                s_local_feature = self.student_local(x)
                t_local_feature = self.teacher(x)
                t_local_feature = (t_local_feature - self.teacher_mean_sum) / self.teacher_std_sum
            DST = torch.mean(torch.pow(t_local_feature - s_local_feature, 2), dim=1, keepdim=True)
            DSA = torch.mean(torch.pow(s_global_feature - e_global_feature, 2), dim=1, keepdim=True)
            DST = F.interpolate(DST, size=(256, 256), mode='bilinear', align_corners=False)
            DSA = F.interpolate(DSA, size=(256, 256), mode='bilinear', align_corners=False)

            MST = 0.1 * (DST - self.qast) / (self.qbst - self.qast)
            MSA = 0.1 * (DSA - self.qaae) / (self.qbae - self.qaae)
            amap = MST / 2 + MSA / 2
            amap = 2 * torch.sigmoid(amap) - 1
            amap = amap.cpu().numpy()[:, 0, :, :]
        elif self.hparams['mode'] == 'local':
            with torch.no_grad():
                s_local_feature = self.student_local(x)
                t_local_feature = self.teacher(x)
                t_local_feature = (t_local_feature - self.teacher_mean_sum) / self.teacher_std_sum
            DST = torch.mean(torch.pow(t_local_feature - s_local_feature, 2), dim=1, keepdim=True)
            DST = F.interpolate(DST, size=(256, 256), mode='bilinear', align_corners=False)
            amap = 2 * torch.sigmoid(DST) - 1
            amap = amap.cpu().numpy()[:, 0, :, :]
        elif self.hparams['mode'] == 'global':
            x_global = torch.nn.functional.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)
            with torch.no_grad():
                s_global_feature = self.student_global(x_global)
                if self.hparams['use_local_code']:
                    t_feature = self.teacher(x_global)
                    t_feature = (t_feature - self.teacher_mean_sum) / self.teacher_std_sum
                    e_global_feature = self.autoencoder(t_feature)
                else:
                    e_global_feature = self.autoencoder(x_global)
            DSA = torch.mean(torch.pow(s_global_feature - e_global_feature, 2), dim=1, keepdim=True)
            DSA = F.interpolate(DSA, size=(256, 256), mode='bilinear', align_corners=False)
            amap = 2 * torch.sigmoid(DSA) - 1
            amap = amap.cpu().numpy()[:, 0, :, :]
        return amap

    def get_best_score(self):
        return (torch.sigmoid(self.best_threshold).item() - 0.5) * 2

    def predict(self, x, image_sizes=None, rle_tfm=None,
                score_thresh=None, area_thresh=0, to_objdet_info=False):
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

        # !!! best_threshold, ORT时，如何记录下来？
        if score_thresh is None:
            score_thresh = (torch.sigmoid(self.best_threshold).item() - 0.5) * 2
        x = x.to(self.device)
        input_size = x.shape[-2:]
        # amap = self.predict_amap(x)
        amap = self.forward(x, None)
        amap = amap.cpu().numpy()[:, 0, :, :]
        if to_objdet_info:
            infos = EfficientAD.box_post_process(amap, score_thresh=score_thresh, area_thresh=area_thresh,
                                                 input_size=input_size, image_sizes=image_sizes, box_tfm=rle_tfm, )
        else:
            infos = EfficientAD.rle_post_process(amap, score_thresh=score_thresh, area_thresh=area_thresh,
                                                 input_size=input_size, image_sizes=image_sizes, rle_tfm=rle_tfm, )
        return infos

    def _predict_dataloader(self, dataloader: DataLoader, **kwargs) -> List[Dict]:
        outputs = []
        for images, infos in auto.tqdm(dataloader):
            images = images.to(self.device)
            images = self.tfm_norm(images)
            outs = self.predict(images, [info.image_size for info in infos], **kwargs)
            outputs += outs
        return outputs

    def predict_dataset(self, dataset, bs=1, num_workers=0, rle_tfm=None,
                        score_thresh=0.05, area_thresh=0):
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
                                                   score_thresh=score_thresh, area_thresh=area_thresh)
        for i in range(len(dataset.infos)):
            info = dataset.infos[i]
            pred_info = predict_outputs[i]
            dataset.infos[i] = info + pred_info
        return dataset
