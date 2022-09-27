'''
Copyright (C) 2022 JABIL

'''

__all__ = ['SingleClassificationEval', 'MultiClassificationEval', 'ObjDetectionEval', 'ObjDetectionOrientedEval',
           'InstanceSegmEval', 'SemanticSegmEval']

from .utils import *
import pandas as pd
import numpy as np
from copy import deepcopy
import os


class BaseEval:
    def __init__(self, dataset):
        from ..integrations.fiftyone.utils import get_session
        if_predict = False
        for info in dataset.infos:
            predict_info = info.get_predict_info()
            if len(predict_info['labels']) != 0:
                if_predict = True
                break
        if not if_predict:
            raise ValueError('The predict information does not exist. Perform the predict first!')
        self.dataset = dataset
        self.session = get_session()
        dataset.show()
        labelset = deepcopy(dataset.labelset())
        if 'background' in labelset:
            labelset.remove('background')
        self.labelset = labelset
        self.results = None
        self.iou = None
        self.compute_map = None
        self.confidence = None
        self.fields = set()

    def _filter_class_list(self, fields, num=5):
        '''
        Remove a class that has too few count(<5)
        '''
        classes = self.dataset.labelset()
        if 'background' in classes:
            classes.remove('background')
        new_classes = []
        for cls in classes:
            sum = 0
            for info in self.dataset.infos:
                ground_truth_info = info.get_ground_truth_info()
                if cls in ground_truth_info['labels'] and info.split_type in fields:
                    sum += 1
                if sum >= num:
                    new_classes.append(cls)
                    break
        if len(new_classes) == 0:
            print('The number of categories is too small to obtain an effective PR curve!')
        return new_classes

    def _get_field_list(self, fields):
        if fields == 'all':
            fields = ["train", 'val', 'test']
        elif type(fields) is str and fields in ["train", 'val', 'test']:
            fields = [fields]
        elif type(fields) is list:
            pass
        else:
            raise ValueError('The unknown fields!')
        return fields

    def _get_field_dataset(self, fields='test', confidence=None):
        '''
        return dataset_view
        '''
        from fiftyone import ViewField as FF
        fields = self._get_field_list(fields)
        dataset_view = self.session.dataset.match_tags(fields)
        if confidence is not None:
            dataset_view = dataset_view.filter_labels("predictions", FF("confidence") > confidence, only_matches=False)
        self.dataset_view = dataset_view
        return dataset_view

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        raise NotImplementedError

    def _eval(self, fields='test', confidence=None, iou=0.5, compute_map=False):
        '''
        get eval result
        '''
        fields = self._get_field_list(fields)
        eval_again = False
        if set(fields) != self.fields:
            eval_again = True
        if self.compute_map != True and compute_map == True:
            eval_again = True
        if self.confidence!=confidence and compute_map==False:
            eval_again = True
        if self.iou != iou:
            eval_again = True
        if self.results is None:
            eval_again = True
        if eval_again:
            fields = self._get_field_list(fields)
            dataset_view = self._get_field_dataset(fields, confidence)
            results = self._get_eval_result(dataset_view, iou, compute_map)
            self.results=results
            self.iou = iou
            self.compute_map = compute_map
            self.confidence = confidence
            self.fields = set(fields)

    def get_table_result(self, fields='test', confidence=0.5, iou=0.5, classes=None):
        '''
        show_table_rusult from result
        '''
        self._eval(fields, confidence, iou)
        report = self.results.report()
        if classes is not None:
            new_report = {}
            for key in report.keys():
                if key in self.labelset and key in classes or key not in self.labelset:
                    new_report[key] = report[key]
            report = new_report
        pd_data = pd.DataFrame.from_dict(report).round(2)
        self.session.view = self.dataset_view
        return pd_data

    def show_confusion_matrix(self, fields='test', confidence=0.5, iou=0.5, classes=None):
        '''
        show confusion_matrix from result
        '''
        self._eval(fields, confidence, iou)
        self.session.view = self.dataset_view
        plot = self.results.plot_confusion_matrix(classes)
        plot.show()
        self.session.plots.attach(plot)

    def show_pr_curve(self, fields='test', classes=None, iou=0.5):
        '''
        show pr_curve from result
        '''
        import re
        fields = self._get_field_list(fields)
        if classes is None:
            classes = self._filter_class_list(fields)
        if len(classes) != 0:
            self._eval(fields, iou=iou, compute_map=True)
            plot = self.results.plot_pr_curves(classes=classes, iou_thresh=iou)
            AP_list = []
            for data in plot._figure.to_dict()['data']:
                name = data['name']
                match = re.match('.*\(AP = (.*)\)',name)
                AP = float(match.group(1))
                AP_list.append(AP)
            AP_list = np.array(AP_list)
            print('mAP:', np.mean(AP_list))
            plot.show()
        self.session.view = self.dataset_view

    def sort_by(self, key, reverse=True):
        self.session.view = self.session.view.sort_by(key, reverse=reverse)

    def _check(self, dltp_path, on_selelct=False):
        if self.session.dataset is None:
            raise ValueError("No dataset!")
        if os.path.exists(dltp_path):
            os.remove(dltp_path)
        if on_selelct:
            if self.session.view is None:
                raise KeyError('No views are selected')

    def export_error_to_dltp(self, dltp_path, confidence=0.5, iou=0.5, on_select=False):
        self._check(dltp_path, on_select)
        new_imgs = []
        new_infos = []
        ground_truth_infos = self.dataset.infos.get_ground_truth_infos()
        predict_infos = self.dataset.infos.get_predict_infos()
        if on_select:
            results = self._get_eval_result(self.session.view, iou, False)
            self.results = None
            iterators = self.session.view
        else:
            self._eval('all', confidence=confidence, iou=iou, compute_map=False)
            results = self.results
            iterators = self.dataset_view
        for sample in iterators:
            if_append = False
            idx = sample.index
            info = deepcopy(ground_truth_infos[idx])
            if sample.ground_truth.__class__.__name__ == 'Detections':
                ground_truth = sample.ground_truth.detections
                predict = sample.predictions.detections
                infos_key = 'boxes'
                info_key = 'box'
            elif sample.ground_truth.__class__.__name__ == 'Polylines':
                ground_truth = sample.ground_truth.polylines
                predict = sample.predictions.polylines
                if 'rot_boxes' in predict_infos[0].keys():
                    infos_key = 'rot_boxes'
                    info_key = 'rot_box'
                else:
                    infos_key = 'polygons'
                    info_key = 'polygon'
            else:
                raise ValueError('dataset type not support!')
            for label in ground_truth:
                eval_type = label.eval
                index = label.index
                if eval_type != 'tp':
                    if_append = True
                    info['labels'][index] = info['labels'][index] + ':miss'
            for label in predict:
                eval_type = label.eval
                index = label.index
                if eval_type != 'tp':
                    if_append = True
                    new_label = predict_infos[idx]['labels'][index] + ':over'
                    annotation = predict_infos[idx][infos_key][index]
                    info.append({'label': new_label, info_key: annotation})
            if if_append:
                new_imgs.append(sample.filepath)
                new_infos.append(info)
        new_dataset = self.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)


class SingleClassificationEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = dataset_view.evaluate_classifications("predictions",
                                                        gt_field="ground_truth",
                                                        eval_key="eval",
                                                        method="simple",
                                                        classes=self.labelset, )
        return results

    def get_table_result(self, fields='test', confidence=None, iou=0.5):
        '''
        show_table_rusult from result
        '''
        pd_data = super().get_table_result(fields=fields, confidence=confidence).T
        pd_data.loc['accuracy', 'precision'] = ''
        pd_data.loc['accuracy', 'recall'] = ''
        pd_data.loc['accuracy', 'support'] = pd_data.loc['macro avg', 'support']
        return pd_data.T.round(2)

    def show_pr_curve(self, fields='test', classes=None, iou=0.5):
        '''
        show pr_curve from result
        '''
        fields = self._get_field_list(fields)
        if classes is None:
            classes = self._filter_class_list(fields)
        dataset_view = self._get_field_dataset(fields)
        results = EvalMultiClassifications(dataset_view, 'predictions',
                                           gt_field="ground_truth",
                                           eval_key="eval",
                                           method="simple",
                                           classes=self.dataset.labelset(),
                                           )
        print('mAP:', results.mAP())
        plot = results.plot_pr_curves(classes=classes, iou_thresh=0.5)
        plot.show()

    def export_error_to_dltp(self, dltp_path, confidence=0.5, iou=0.5, on_select=False):
        self._check(dltp.path, on_select)
        new_imgs = []
        new_infos = []
        if on_select:
            for sample in self.session.view:
                info = self.dataset.infos[sample.index]
                new_imgs.append(sample.filepath)
                new_infos.append(info)
        else:
            self._eval('all', confidence=confidence, iou=iou, compute_map=False)
            for sample in self.session.dataset:
                if sample.eval is not None and not sample.eval:
                    info = self.dataset.infos[sample.index]
                    new_imgs.append(sample.filepath)
                    new_infos.append(info)
        new_dataset = self.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)


class MultiClassificationEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = EvalMultiClassifications(dataset_view, 'predictions',
                                           gt_field="ground_truth",
                                           eval_key="eval",
                                           method="simple",
                                           classes=self.labelset,
                                           )
        return results

    def show_confusion_matrix(self, fields='test', confidence=0.5, iou=0.5):
        raise KeyError('Multi classification not support confusion_matrix')

    def export_error_to_dltp(self, dltp_path, confidence=0.5, iou=0.5, on_select=False):
        self._check(dltp.path, on_select)
        new_imgs = []
        new_infos = []
        ground_truth_infos = self.dataset.infos.get_ground_truth_infos()
        predict_infos = self.dataset.infos.get_predict_infos()
        if on_select:
            for sample in self.session.view:
                info = self.dataset.infos[sample.index]
                new_imgs.append(sample.filepath)
                new_infos.append(info)
        else:
            for index, (ground_truth_info, predict_info) in enumerate(zip(ground_truth_infos, predict_infos)):
                preditc_list = []
                for label, score in zip(predict_info['labels'], predict_info['scores']):
                    if score >= confidence:
                        preditc_list.append(label)
                error = False
                if len(ground_truth_info) != len(preditc_list):
                    error = True
                for i in preditc_list:
                    if i not in ground_truth_info['labels']:
                        error = True
                if error:
                    info = self.dataset.infos[index]
                    img = self.dataset.imgs[index]
                    new_imgs.append(img)
                    new_infos.append(info)
        new_dataset = self.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)


class ObjDetectionEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = dataset_view.evaluate_detections("predictions",
                                                   gt_field="ground_truth",
                                                   eval_key="eval",
                                                   iou=iou,
                                                   compute_mAP=compute_map,
                                                   )
        return results


class ObjDetectionOrientedEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = dataset_view.evaluate_detections("predictions",
                                                   gt_field="ground_truth",
                                                   eval_key="eval",
                                                   iou=iou,
                                                   compute_mAP=compute_map,
                                                   )
        return results


class InstanceSegmEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = dataset_view.evaluate_detections("predictions",
                                                   gt_field="ground_truth",
                                                   eval_key="eval",
                                                   iou=iou,
                                                   compute_mAP=compute_map,
                                                   )
        return results


class SemanticSegmEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = dataset_view.evaluate_segmentations(
            "predictions",
            gt_field="ground_truth",
            eval_key="eval_simple",
            mask_targets=self.session.dataset.default_mask_targets
        )
        for sample in dataset_view:
            mask = sample.ground_truth.mask
            mask_target = sample.predictions.mask
            inter_sum = 0
            union_sum = 0
            target_area = {}
            sum_area = mask.shape[0] * mask.shape[1]
            for index, item in enumerate(self.dataset.labelset()):
                if index == 0:
                    continue
                mask_temp = np.zeros_like(mask)
                mask_target_temp = np.zeros_like(mask)
                mask_temp[mask == index] = 1
                mask_target_temp[mask_target == index] = 1
                target_area[item] = np.sum(mask_target_temp).item() / sum_area
                inter = mask_temp * mask_target_temp
                union = np.sum(mask_temp + mask_target_temp - inter)
                inter = np.sum(inter)
                inter_sum += inter
                union_sum += union
            iou = (inter_sum + 1e-8) / (union_sum + 1e-8)
            for label in self.dataset.labelset():
                if label != 'background':
                    sample[f'{label}_area'] = target_area[label]
            sample['iou'] = iou
            sample.save()
        return results

    def get_table_result(self, fields='test', confidence=None, iou=0.5):
        '''
        show_table_rusult from result
        '''
        fields = self._get_field_list(fields)
        pd_data = super().get_table_result(fields=fields, confidence=None, iou=iou).T
        pd_data = add_iou_columns(self.dataset_view, pd_data)
        return pd_data.T.round(2)

    def show_confusion_matrix(self, fields='test', confidence=None, iou=0.5, classes=None):
        '''
        show confusion_matrix from result
        '''
        fields = self._get_field_list(fields)
        self.session.view = None
        self._eval(fields=fields, confidence=None, iou=iou)
        plot = self.results.plot_confusion_matrix(classes)
        plot.show()

    def export_error_to_dltp(self, dltp_path, confidence=0.5, iou=0.5, on_select=False):
        self._check(dltp.path, on_select)
        new_imgs = []
        new_infos = []
        if on_select:
            for sample in self.session.view:
                info = self.dataset.infos[sample.index]
                new_imgs.append(sample.filepath)
                new_infos.append(info)
        else:
            for sample in self.session.dataset:
                if not hasattr(sample, 'iou'):
                    continue
                if sample.iou is not None and sample.iou <= iou:
                    info = self.dataset.infos[sample.index]
                    new_imgs.append(sample.filepath)
                    new_infos.append(info)
        new_dataset = self.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)
