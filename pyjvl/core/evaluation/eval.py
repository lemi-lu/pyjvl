'''
Copyright (C) 2022 JABIL

'''

__all__ = ['SingleClassificationEval', 'MultiClassificationEval', 'ObjDetectionEval', 'ObjDetectionOrientedEval',
           'InstanceSegmEval', 'SemanticSegmEval']

from .utils import *
import pandas as pd
import numpy as np
from copy import deepcopy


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
            dataset_view = dataset_view.filter_labels("predictions", FF("confidence") > confidence)
        self.dataset_view = dataset_view
        return dataset_view

    def _get_eval_result(self, dataset_view, iou=0.5):
        raise NotImplementedError

    def _eval(self, fields='test', confidence=None, iou=0.5):
        '''
        get eval result
        '''
        fields = self._get_field_list(fields)
        dataset_view = self._get_field_dataset(fields, confidence)
        results = self._get_eval_result(dataset_view, iou)
        return results

    def get_table_result(self, fields='test', confidence=None, iou=0.5):
        '''
        show_table_rusult from result
        '''
        fields = self._get_field_list(fields)
        results = self._eval(fields, confidence, iou)
        report = results.report()
        pd_data = pd.DataFrame.from_dict(report).round(2)
        return pd_data

    def show_confusion_matrix(self, fields='test', confidence=None, iou=0.5):
        '''
        show_confusion_matrix from result
        '''
        self.session.view = None
        fields = self._get_field_list(fields)
        results = self._eval(fields, confidence, iou)
        plot = results.plot_confusion_matrix()
        self.session.plots.attach(plot)
        plot.show()

    def show_pr_curve(self, fields='test', classes=None, iou=0.5):
        '''
        show_confusion_matrix from result
        '''
        fields = self._get_field_list(fields)
        if classes is None:
            classes = self._filter_class_list(fields)
        if len(classes) != 0:
            results = self._eval(fields, iou=iou)
            print('mAP:', results.mAP())
            plot = results.plot_pr_curves(classes=classes)
            plot.show()

    def sort_by(self, key, reverse=True):
        self.session.view = self.session.dataset.sort_by(key, reverse=reverse)

    def export_error_to_dltp(self, dltp_path):
        if self.session.dataset is None:
            raise ValueError("No dataset!")
        new_imgs = []
        new_infos = []
        ground_truth_infos = self.dataset.infos.get_ground_truth_infos()
        predict_infos = self.dataset.infos.get_predict_infos()
        for sample in self.dataset:
            idx = sample.index
            info = deepcopy(ground_truth_infos[idx])
            new_imgs.append(sample.filepath)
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
                    info['labels'][index] = 'missing:' + info['labels'][index]
            for label in predict:
                eval_type = label.eval
                index = label.index
                if eval_type != 'tp':
                    new_label = 'predict:' + predict_infos[idx]['labels'][index]
                    annotation = predict_infos[idx][infos_key][index]
                    info.append({'label': new_label, info_key: annotation})



            if sample.ground_truth.__class__.__name__ == 'Detections':
                for label in sample.ground_truth.detections:
                    eval_type = label.eval
                    index = label.index
                    if eval_type != 'tp':
                        info['labels'][index] = 'missing:' + info['labels'][index]
                for label in sample.predictions.detections:
                    eval_type = label.eval
                    index = label.index
                    if eval_type != 'tp':
                        new_label = 'predict:' + predict_infos[idx]['labels'][index]
                        new_box = predict_infos[idx]['boxes'][index]
                        info.append({'label': new_label, 'box': new_box})
            elif sample.ground_truth.__class__.__name__ == 'Polylines':
                for label in sample.ground_truth.polylines:
                    eval_type = label.eval
                    index = label.index
                    if eval_type != 'tp':
                        info['labels'][index] = 'missing:' + info['labels'][index]
                for label in sample.predictions.polylines:
                    eval_type = label.eval
                    index = label.index
                    if eval_type != 'tp':
                        new_label = 'predict:' + predict_infos[index]['labels'][index]
                        if 'rot_boxes' in predict_infos[idx].keys():
                            rot_box = predict_infos[index]['rot_boxes'][index]
                            info.append({'label': new_label, 'rot_box': rot_box})
                        else:
                            polygon = predict_infos[index]['polygons'][index]
                            info.append({'label': new_label, 'polygon': polygon})
            else:
                raise ValueError('dataset type not support!')
            new_infos.append(info)
        new_dataset = self.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)

    def export_selected_to_dltp(self, dltp_path):
        if self.session.view is None:
            raise ValueError("No data is selected, please select data in fiftyone first")
        ground_truth_infos = self.dataset.infos.get_ground_truth_infos()
        predict_infos = self.dataset.infos.get_predict_infos()
        new_imgs = []
        new_infos = []
        for sample in self.session.view:
            idx = sample.index
            info = deepcopy(ground_truth_infos[idx])
            new_imgs.append(sample.filepath)
            missing_idx = []
            predict_idx = []
            if sample.ground_truth.__class__.__name__ == 'Detections':
                for label in sample.ground_truth.detections:
                    missing_idx.append(label.index)
                for label in sample.predictions.detections:
                    predict_idx.append(label.index)
            elif sample.ground_truth.__class__.__name__ == 'Polylines':
                for label in sample.ground_truth.polylines:
                    missing_idx.append(label.index)
                for label in sample.predictions.polylines:
                    predict_idx.append(label.index)

            for idx2 in missing_idx:
                info['labels'][idx2] = 'missing:' + info['labels'][idx2]
            for idx2 in predict_idx:
                if 'boxes' in predict_infos[idx].keys():
                    new_label = 'predict:' + predict_infos[idx]['labels'][idx2]
                    new_box = predict_infos[idx]['boxes'][idx2]
                    info.append({'label': new_label, 'box': new_box})
                elif 'rot_boxes' in predict_infos[idx].keys():
                    new_label = 'predict:' + predict_infos[idx]['labels'][idx2]
                    new_box = predict_infos[idx]['rot_boxes'][idx2]
                    info.append({'label': new_label, 'rot_box': new_box})
                elif 'polygons' in predict_infos[idx].keys():
                    new_label = 'predict:' + predict_infos[idx]['labels'][idx2]
                    new_box = predict_infos[idx]['polygons'][idx2]
                    info.append({'label': new_label, 'polygon': new_box})
                else:
                    raise ValueError('The prediction information format is not support')
            new_infos.append(info)
        new_dataset = self.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)


class SingleClassificationEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5):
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
        fields = self._get_field_list(fields)
        pd_data = super().get_table_result(fields=fields, confidence=confidence).T
        pd_data.loc['accuracy', 'precision'] = ''
        pd_data.loc['accuracy', 'recall'] = ''
        pd_data.loc['accuracy', 'support'] = pd_data.loc['macro avg', 'support']
        return pd_data.T.round(2)

    def show_pr_curve(self, fields='test', classes=None, iou=0.5):
        '''
        show_confusion_matrix from result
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
        plot = results.plot_pr_curves(classes=classes)
        plot.show()


class MultiClassificationEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5):
        results = EvalMultiClassifications(dataset_view, 'predictions',
                                           gt_field="ground_truth",
                                           eval_key="eval",
                                           method="simple",
                                           classes=self.labelset,
                                           )
        return results

    def show_confusion_matrix(self, fields='test', confidence=None, iou=0.5):
        raise KeyError('Multi classification not support confusion_matrix')


class ObjDetectionEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5):
        results = dataset_view.evaluate_detections("predictions",
                                                   gt_field="ground_truth",
                                                   eval_key="eval",
                                                   iou=iou,
                                                   compute_mAP=True,
                                                   )
        return results


class ObjDetectionOrientedEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5):
        results = dataset_view.evaluate_detections("predictions",
                                                   gt_field="ground_truth",
                                                   eval_key="eval",
                                                   iou=iou,
                                                   compute_mAP=True,
                                                   )
        return results


class InstanceSegmEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5):
        results = dataset_view.evaluate_detections("predictions",
                                                   gt_field="ground_truth",
                                                   eval_key="eval",
                                                   iou=iou,
                                                   compute_mAP=True,
                                                   )
        return results


class SemanticSegmEval(BaseEval):
    def __init__(self, dataset):
        super().__init__(dataset)

    def _get_eval_result(self, dataset_view, iou=0.5):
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
        result = super().get_table_result(fields=fields, confidence=None, iou=iou).T
        result = add_iou_columns(self.dataset_view, result)
        return result.T.round(2)

    def show_confusion_matrix(self, fields='test', confidence=None, iou=0.5):
        '''
        show_confusion_matrix from result
        '''
        fields = self._get_field_list(fields)
        results = self._eval(fields=fields, confidence=None, iou=iou)
        plot = results.plot_confusion_matrix()
        plot.show()
