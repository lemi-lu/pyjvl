'''
Copyright (C) 2022 JABIL

'''

__all__ = ['SingleClassificationEval', 'MultiClassificationEval', 'ObjDetectionEval', 'ObjDetectionOrientedEval',
           'InstanceSegmEval', 'SemanticSegmEval', 'AnomalyEval', 'read_eval_from_pkl']

from .utils import *
from .ui import *
import pandas as pd
import numpy as np
from copy import deepcopy
from tqdm.autonotebook import tqdm
import os
import json
from ..integrations.fiftyone.utils import get_session

pd.set_option("display.max_columns", 100)

def read_eval_from_pkl(pkl_path):
    import pickle
    with open(pkl_path, 'rb') as f:
        save_dict = pickle.load(f)
    class_name = save_dict['class_name']
    if class_name == 'AnomalyEval':
        return AnomalyEval.from_pkl(pkl_path)
    else:
        return BaseEval._from_save_dict(save_dict)


class BaseEval:
    def __init__(self, dataset, show=True, show_chart=False, compute_matedata=False, name=None, in_jupyter=None):
        self.show_chart = show_chart
        self.compute_matedata = compute_matedata
        self.show = show
        self.dataset = dataset
        self.name = name
        self.in_jupyter = in_jupyter
        
        if_predict = False
        for info in dataset.infos:
            predict_info = info.get_predict_info()
            if len(predict_info['labels']) != 0:
                if_predict = True
                break
        if not if_predict:
            raise ValueError('There is no predict annotation! maybe all predict \
                         It could be that no predictions were made or that all predictions were None')
        if show:
            self.show_dataset()
        else:
            self.fiftyone_dataset = self.dataset.to_fiftyone()
        labelset = deepcopy(dataset.labelset())
        if 'background' in labelset:
            labelset.remove('background')
        self.labelset = labelset
        self.results = None
        self.iou = None
        self.compute_map = None
        self.confidence = None
        self.fields = set()
        self.conf_dict = None
        self.conf_dict = self.get_conf_dict()

    def _get_save_dict(self):
        class_name = self.__class__.__name__
        if class_name == 'SingleClassificationEval':
            save_class = SingleClassificationEval(None, _load=True)
        elif class_name == 'MultiClassificationEval':
            save_class = MultiClassificationEval(None, _load=True)
        elif class_name == 'ObjDetectionEval':
            save_class = ObjDetectionEval(None, _load=True)
        elif class_name == 'ObjDetectionOrientedEval':
            save_class = ObjDetectionOrientedEval(None, _load=True)
        elif class_name == 'InstanceSegmEval':
            save_class = InstanceSegmEval(None, _load=True)
        elif class_name == 'SemanticSegmEval':
            save_class = SemanticSegmEval(None, _load=True)
        else:
            raise ValueError('Unsupport pkl!')

        save_class.dataset_view=None
        save_class.results = None
        save_class.iou = None
        save_class.compute_map = None
        save_class.confidence = None
        save_class.fields = set()

        save_class.show = self.show
        save_class.show_chart = self.show_chart
        save_class.compute_matedata = self.compute_matedata
        save_class.name = self.name
        save_class.in_jupyter = self.in_jupyter
        save_class.labelset = self.labelset
        save_class.conf_dict = self.conf_dict

        save_dict = {}
        save_dict['dataset'] = self.dataset
        save_dict['name'] = self.name
        save_dict['class_name'] = class_name
        save_dict['fiftyone_dataset'] = self.fiftyone_dataset.to_json()
        save_dict['save_class'] = save_class
        return save_dict

    def _make_dir_not_exist(self, save_dir):
        dir_name = os.path.dirname(save_dir)
        if not os.path.exists(dir_name):  # os模块判断并创建
            os.mkdir(dir_name)

    def _save_template_ipynb(self, save_path):
        import shutil
        origin_path = os.path.join(os.path.dirname(__file__), 'resource', 'evaluate_template.ipynb')
        shutil.copy(origin_path, save_path)

    def to_pkl(self, save_path, save_jupyter=True):
        import pickle
        save_dict = self._get_save_dict()
        dir_path = os.path.dirname(save_path)
        with open(save_path, 'wb') as f:
            pickle.dump(save_dict, f)
        if save_jupyter:
            self._save_template_ipynb(os.path.join(dir_path, 'evaluate_template.ipynb'))

    @classmethod
    def _from_save_dict(cls, save_dict):
        import pickle
        from datetime import datetime
        import fiftyone as fo
        now_time = datetime.now()
        if save_dict['name'] is None:
            name = 'temp_' + now_time.strftime('%y.%m.%d.%H.%M.%S.%f')
        else:
            name = save_dict['name']
        dataset = fo.Dataset(name, persistent=False, overwrite=True)
        save_class = save_dict['save_class']
        save_class.dataset = save_dict['dataset']
        save_class.fiftyone_dataset = dataset.from_json(save_dict['fiftyone_dataset'])
        if save_class.show:
            save_class.show_dataset()
        return save_class

    @classmethod
    def from_pkl(cls, save_path):
        import pickle
        with open(save_path, 'rb') as f:
            save_dict = pickle.load(f)
        save_class = cls._from_save_dict(save_dict)
        return save_class

    def to_dist(self, save_dir, fields=['val', 'test']):
        self.save_table_result(os.path.join(save_dir, 'part_table.csv'), fields=fields)
        self.save_pr_curve(os.path.join(save_dir, 'pr_curve.png'), fields=fields)
        self.save_confusion_matrix(os.path.join(save_dir, 'confusion_matrix.png'), fields=fields)
        self.to_pkl(os.path.join(save_dir, 'evaluate.pkl'))
        self.export_error_to_dltp(os.path.join(save_dir, 'error.dltp'), fields=fields)

    def show_dataset(self):        
        from IPython.display import display
        from pyjvl.core.integrations.fiftyone import show_fiftyone_dataset
        self.fiftyone_dataset = self.dataset.to_fiftyone(self.name)
        if self.compute_matedata:
            self.fiftyone_dataset.compute_metadata()
        show_fiftyone_dataset(self.fiftyone_dataset, self.in_jupyter)
        if len(self.dataset.infos) == 0:
            raise ValueError('The data set is empty!')
        if self.show_chart:
            self.dataset.show_interactive_chart()
        self.session = get_session()
        self.dataset_view=None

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
        dataset_view = self.fiftyone_dataset.match_tags(fields)
        if confidence is not None and type(confidence) is str:
            dataset_view = dataset_view.filter_labels("predictions", FF("confidence") > confidence, only_matches=False)
        elif type(confidence) is dict:
            expr = None
            for label in confidence.keys():
                score = confidence[label]
                temp_expr = (FF("label") == label) & (FF("confidence") > score)
                expr = expr | temp_expr
            dataset_view = dataset_view.filter_labels("predictions", expr, only_matches=False)
        self.dataset_view = dataset_view
        return dataset_view

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        raise NotImplementedError

    def _eval(self, fields=['test', 'val'], confidence=None, iou=0.5, compute_map=False):
        '''
        get eval result
        '''
        if confidence is None:
            confidence = self.get_confidence()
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

    def get_confidence(self):
        return self.conf_dict

    def get_total_result(self, confidence=None):
        raise NotImplementedError

    def get_table_result(self, fields=['test', 'val'], confidence=None, iou=0.5, classes=None):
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
        if 'accuracy' in report.keys():
            del report['accuracy']
        pd_data = pd.DataFrame.from_dict(report).round(2)
        if self.show:
            self.session.view = self.dataset_view
        return pd_data

    def show_table_result(self, fields=['test', 'val'], confidence=None, iou=0.5, classes=None):
        pd_data = self.get_table_result(fields=fields, confidence=confidence, iou=iou, classes=classes)
        display(pd_data)

    def save_table_result(self, save_dir, fields=['test', 'val'], confidence=None, iou=0.5, classes=None):
        pd_data = self.get_table_result(fields=fields, confidence=confidence, iou=iou, classes=classes)
        self._make_dir_not_exist(save_dir)
        pd_data.to_csv(save_dir)

    def _get_miss_over_tab(self, count_list, miss, over, true):
        count_list = np.array(count_list)
        count_array = np.zeros_like(count_list)
        count_array[count_list==0] = 1
        Good = np.sum(count_array).item()
        Bad = len(count_array) - Good

        result_pd = pd.DataFrame(columns = ['Good','Bad','Miss', 'Over' ,'OK', 'Total'], index = ['Count', 'Real ratio(%)','Total ratio(%)'])
        total = Good + Bad + 1e-12
        result_pd.loc['Count'] = [Good, Bad, miss, over, true, Good + Bad]
        result_pd.loc['Real ratio(%)'] = [1, 1, miss / (Bad + 1e-12), over / (Good + 1e-12), true / total, 1]
        result_pd.loc['Total ratio(%)'] = [Good / total, Bad / total, miss / total, over / total, true / total, 1]

        result_pd.loc['Real ratio(%)',:] = result_pd.loc['Real ratio(%)',:].map(lambda x:format(x,'.2%'))
        result_pd.loc['Total ratio(%)',:] = result_pd.loc['Total ratio(%)',:].map(lambda x:format(x,'.2%'))
        result_pd.loc['Real ratio(%)',['Good', 'Bad', 'OK', 'Total']] = ''
        pd_with_style = result_pd.style.highlight_between(subset=['Miss', 'Over'])
        return pd_with_style

    def get_over_miss_result(self, fields=['test', 'val'], confidence=None, iou=0.5, level='image_level'):
        from pyjvl.core.utilities.box import calc_box_iou, calc_rot_box_iou
        from pyjvl.core.utilities.region import calc_polygon_iou
        if confidence is None:
            confidence = self.get_confidence()
        if self.dataset.__class__.__name__ == 'ObjDetectionDataset':
            calc_iou = calc_box_iou
        elif self.dataset.__class__.__name__ == 'ObjDetectionOrientedDataset':
            calc_iou = calc_rot_box_iou
        elif self.dataset.__class__.__name__ == 'InstanceSegmDataset':
            calc_iou = calc_polygon_iou
        else:
            raise ValueError('Unsupported dataset type!')

        if level not in ['image_level','obj_count','obj_iou']:
            raise ValueError('Unsupport level value!')

        fields = self._get_field_list(fields)
        if type(confidence) == float:
            label_dict = {}
            for i in self.dataset.infos.labelset()[1:]:
                label_dict[i] = confidence
        else:
            label_dict = confidence
            for i in self.dataset.infos.labelset()[1:]:
                if i not in label_dict.keys():
                    label_dict[i] = 0.5
        over, miss, true = 0, 0, 0
        count_list = []
        for info in self.dataset.infos:
            if info.split_type in fields:
                gt_info = info.get_ground_truth_info()
                pred_info = info.get_predict_info()
                if_miss = False
                if_over = False
                if level == 'image_level':
                    pred_num = 0
                    gt_num = 0
                    for label, score in zip(info['labels'], info['scores']):
                        if score is None:
                            gt_num+=1
                        elif score>=label_dict[label]:
                            pred_num+=1
                    if gt_num == 0 and pred_num != 0:
                        if_over = True
                    elif gt_num !=0 and pred_num == 0:
                        if_miss = True
                elif level == 'obj_count':
                    gt_dict = {}
                    pred_dict = {}
                    for label, score in zip(info['labels'], info['scores']):
                        if score is None:
                            if label not in gt_dict.keys():
                                gt_dict[label]=1
                            else:
                                gt_dict[label]+=1
                        elif score>=label_dict[label]:
                            if label not in pred_dict.keys():
                                pred_dict[label]=1
                            else:
                                pred_dict[label]+=1
                    for key in (gt_dict | pred_dict).keys():
                        if key in gt_dict.keys():
                            gt_num = gt_dict[key]
                        else:
                            gt_num = 0

                        if key in pred_dict.keys():
                            pred_num = pred_dict[key]
                        else:
                            pred_num = 0
                        if gt_num>pred_num:
                            if_miss = True
                        if gt_num<pred_num:
                            if_over = True
                elif level == 'obj_iou':
                    gt_label_lst = gt_info['labels']
                    gt_box_lst = gt_info['boxes']
                    pred_label_lst = []
                    pred_box_lst = []
                    for label, box, score in zip(pred_info['labels'], pred_info['boxes'], pred_info['scores']):
                        if score >= label_dict[label]:
                            pred_label_lst.append(label)
                            pred_box_lst.append(box)
                    pred_traverse = [False]*len(pred_label_lst)
                    if len(gt_label_lst) == 0 and len(pred_label_lst) != 0:
                        if_over = True
                    if len(gt_label_lst) != 0 and len(pred_label_lst) == 0:
                        if_miss = True
                    if_miss = False
                    if_over = False
                    for label, box in zip(gt_label_lst, gt_box_lst):
                        max_index = -1
                        max_iou = -1
                        for index, (pred_label, pred_box, if_match) in enumerate(zip(pred_label_lst, pred_box_lst, pred_traverse)):
                            if not if_match and label==pred_label:
                                cur_iou = calc_iou(box, pred_box)
                                if cur_iou >= max(iou, max_iou):
                                    max_iou = cur_iou
                                    max_index = index
                        if max_iou != -1:
                            pred_traverse[max_index] = True
                        else:
                            if_miss = True
                    for i in pred_traverse:
                        if not i:
                            if_over = True
                count_list.append(len(gt_info['labels']))
                if if_miss:
                    miss += 1
                if if_over:
                    over += 1
                if not if_miss and not if_over:
                    true += 1

        pd_with_style = self._get_miss_over_tab(count_list, miss, over, true)
        return pd_with_style

    def show_over_miss_result(self):
        UI = OverMissResultUI(self)
        return UI.show_over_miss_result()

    def show_confusion_matrix(self, fields=['test', 'val'], confidence=None, iou=0.5, classes=None):
        '''
        show confusion_matrix from result
        '''
        self._eval(fields, confidence, iou)
        if self.show:
            self.session.view = self.dataset_view

        plot = self.results.plot_confusion_matrix(classes)
        confusion_matrix = plot._figure.data[1]['z']
        text_size = int(100 / max(confusion_matrix.shape)) + 3
        plot._figure.data[1]['text'] = confusion_matrix
        plot._figure.data[1]['texttemplate']="%{text}"
        plot._figure.data[1]['textfont']={"size":text_size}
        plot._selectedw['text'] = confusion_matrix
        plot._selectedw['texttemplate']="%{text}"
        plot._selectedw['textfont']={"size":text_size}
        plot._widget.data[1]['text'] = confusion_matrix
        plot._widget.data[1]['texttemplate'] = "%{text}"
        plot._widget.data[1]['textfont'] = {"size":text_size}
        if self.show:
            self.session.plots.attach(plot)
        return plot

    def save_confusion_matrix(self, save_dir, fields=['test', 'val'], confidence=None, iou=0.5, classes=None):
        self._make_dir_not_exist(save_dir)
        fig = self.show_confusion_matrix(fields=fields, confidence=confidence, iou=iou, classes=classes)
        img = fig._figure.to_image('png')
        with open(save_dir, 'wb') as f:
            f.write(img)

    def get_conf_dict(self, recalculate=False):
        import re
        def get_best_conf(data):
            max_f = -1
            max_conf = 0.5
            for conf, p, r in zip(data['customdata'], data['x'], data['y']):
                f = 2*(p * r) / (p + r + 1e-12)
                if f>=max_f:
                    max_f = f
                    max_conf = conf
            return max_conf

        conf_dict = {}
        if self.conf_dict is None or recalculate:
            plot = self.show_pr_curve(fields=['test', 'val'], classes=None, show_mAP=False)
            if plot is None:
                for label in self.labelset:
                    conf_dict[label] = 0.5
                return conf_dict
            if hasattr(plot, '_figure'):
                datas = plot._figure.to_dict()['data']
            else:
                datas = plot.to_dict()['data']
            for data in datas:
                name = data['name']
                match = re.match('.*\(AP = (.*)\)',name)
                name = data['name'].split()[0]
                AP = float(match.group(1))
                if AP>=0.1:
                    conf = get_best_conf(data)
                else:
                    conf = 0.5
                conf_dict[name] = conf
            for label in self.labelset:
                if label not in conf_dict.keys():
                    conf_dict[label] = 0.5
        else:
            conf_dict = self.conf_dict
        return conf_dict

    def show_pr_curve(self, fields=['test', 'val'], classes=None, iou=0.5, show_mAP=True, results=None):
        '''
        show pr_curve from result
        '''
        import re
        fields = self._get_field_list(fields)
        if classes is None:
            classes = self._filter_class_list(fields)
        if len(classes) != 0:
            self._eval(fields, iou=iou, compute_map=True)
            if results is None:
                results = self.results
            plot = results.plot_pr_curves(classes=classes, iou_thresh=iou)
            if show_mAP:
                AP_list = []
                if hasattr(plot, '_figure'):
                    datas = plot._figure.to_dict()['data']
                else:
                    datas = plot.to_dict()['data']
                for data in datas:
                    name = data['name']
                    match = re.match('.*\(AP = (.*)\)',name)
                    AP = float(match.group(1))
                    AP_list.append(AP)
                AP_list = np.array(AP_list)
                print('mAP:', np.mean(AP_list))
        else:
            plot = None
        if self.show:
            self.session.view = self.dataset_view
        return plot

    def save_pr_curve(self, save_dir, fields=['test', 'val'], classes=None, iou=0.5):
        self._make_dir_not_exist(save_dir)
        fig = self.show_pr_curve(fields=fields, classes=classes, iou=iou, show_mAP=False)
        if fig is not None:
            img = fig.to_image()
            with open(save_dir, 'wb') as f:
                f.write(img)

    def sort_by(self, key, reverse=True):
        if self.show:
            self.session.view = self.session.view.sort_by(key, reverse=reverse)

    def _check(self, dltp_path, on_selelct=False):
        if self.show:
            if self.session.dataset is None:
                raise ValueError("No dataset!")
            if on_selelct:
                if self.session.view is None:
                    raise ValueError('No views are selected')
        if os.path.exists(dltp_path):
            os.remove(dltp_path)

    def export_error_to_dltp(self, dltp_path, fields=['val', 'test'], confidence=None, iou=0.5, on_select=False):
        self._check(dltp_path, on_select)
        new_imgs = []
        new_infos = []
        ground_truth_infos = self.dataset.infos.get_ground_truth_infos()
        predict_infos = self.dataset.infos.get_predict_infos()
        if on_select:
            if not self.show:
                raise ValueError('not show dataset!')
            self.results = None
            iterators = self.session.view
        else:
            self._eval(fields, confidence=confidence, iou=iou, compute_map=False)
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
    def __init__(self, dataset, show=True, show_chart=False, compute_matedata=False, _load=False, name=None, in_jupyter=None):
        if not _load:
            super().__init__(dataset, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name, in_jupyter=in_jupyter)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = dataset_view.evaluate_classifications("predictions",
                                                        gt_field="ground_truth",
                                                        eval_key="eval",
                                                        method="simple",
                                                        classes=self.labelset, )
        return results

    def _get_metric(self, fields=['test', 'val']):
        fields = self._get_field_list(fields)
        pred_list = []
        ground_truth_list = []
        for info in self.dataset.infos:
            if info.split_type not in fields:
                continue
            pred = [0] * len(self.labelset)
            ground_truth = [0] * len(self.labelset)
            for label, score in zip(info['labels'], info['scores']):
                label_index = self.labelset.index(label)
                if score is None:
                    ground_truth[label_index] = 1
                else:
                    pred[label_index] = score
            pred_list.append(pred)
            ground_truth_list.append(ground_truth)
        if len(ground_truth_list) == 0 or len(ground_truth_list) != len(pred_list):
            raise ValueError(f'No data find in {fields}!')
        pred_array = np.array(pred_list)
        ground_truth_array = np.array(ground_truth_list)
        metric = GlobalMetric(pred_array, ground_truth_array, self.labelset)
        return metric

    def get_total_result(self, fields=['test', 'val'], confidence=None):
        if confidence is None:
            confidence = self.get_confidence()
        metric = self._get_metric(fields=fields)
        accuracy = metric.accuracy_mean(confidence)
        accuracy_multiclass = metric.accuracy_multiclass()
        hamming_distance = metric.hamming_distance(confidence)
        AUROC = metric.AUROC()
        macroAUROC = metric.AUROC()
        pd_data = pd.DataFrame(columns=['Accuracy', 'Hamming_distance', 'AUROC', 'macroAUROC'])
        pd_data.loc['indicators'] = [accuracy_multiclass, hamming_distance, AUROC, macroAUROC]
        pd_data = pd_data.round(3)
        return pd_data

    def show_table_result(self, fields=['test', 'val'], confidence=None, iou=0.5, classes=None):
        pd_data = self.get_table_result(fields=fields, confidence=confidence, iou=iou, classes=classes)
        display(pd_data)
        if self.dataset.infos.get_dist().keys() != 0:
            total_pd_data = self.get_total_result(fields=fields, confidence=confidence)
        display(total_pd_data)

    def save_table_result(self, save_dir, fields=['test', 'val'], confidence=None, iou=0.5, classes=None):
        dir_path=os.path.dirname(save_dir)
        pd_data = self.get_table_result(fields=fields, confidence=confidence, iou=iou, classes=classes)
        self._make_dir_not_exist(save_dir)
        pd_data.to_csv(save_dir)
        if self.dataset.infos.get_dist().keys() != 0:
            total_pd_data = self.get_total_result(fields=fields, confidence=confidence)
            total_pd_data.to_csv(os.path.join(dir_path, 'total_tab.csv'))

    def show_confusion_matrix(self, fields=['test', 'val'], classes=None):
        '''
        show confusion_matrix from result
        '''
        plot = super().show_confusion_matrix(fields=fields, confidence=0, classes=classes)
        return plot

    def save_confusion_matrix(self, save_dir, fields=['test', 'val'], classes=None):
        self._make_dir_not_exist(save_dir)
        fig = self.show_confusion_matrix(fields=fields, classes=classes)
        img = fig._figure.to_image('png')
        with open(save_dir, 'wb') as f:
            f.write(img)

    def show_pr_curve(self, fields=['test', 'val'], classes=None, show_mAP=True, results=None):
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
        plot = super().show_pr_curve(fields=fields, classes=classes, show_mAP=show_mAP, results=results)
        return plot

    def save_pr_curve(self, save_dir, fields=['test', 'val'], classes=None):
        self._make_dir_not_exist(save_dir)
        fig = self.show_pr_curve(fields=fields, classes=classes, show_mAP=False)
        if fig is not None:
            img = fig.to_image()
            with open(save_dir, 'wb') as f:
                f.write(img)

    def get_over_miss_result(self, fields=['test', 'val'], confidence=None):
        if 'OK' not in self.labelset and 'good' not in self.labelset:
            raise ValueError('not find OK or good in labelset!')
        fields = self._get_field_list(fields)
        if confidence is None:
            confidence = self.get_confidence()
        if type(confidence) == float:
            label_dict = {}
            for i in self.dataset.infos.labelset():
                label_dict[i] = confidence
        else:
            label_dict = confidence
            for i in self.dataset.infos.labelset():
                if i not in label_dict.keys():
                    label_dict[i] = 0.5

        over, miss, true = 0, 0, 0
        count_list = []
        for info in self.dataset.infos:
            if info.split_type in fields:
                gt_info = info.get_ground_truth_info()
                pred_info = info.get_predict_info()
                if gt_info['labels'][0] not in ['OK', 'good']:
                    gt = 'NG'
                    count_list.append(1)
                else:
                    gt = 'OK'
                    count_list.append(0)
                pred = 'OK'
                for pred_label, pred_conf in zip(pred_info['labels'], pred_info['scores']):
                    if pred_conf <= label_dict[pred_label] and pred_label in ['good', 'OK']:
                        pred = 'NG'
                    if pred_conf >= label_dict[pred_label] and pred_label not in ['good', 'OK']:
                        pred = 'NG'
                if gt == 'NG' and pred == 'OK':
                    miss += 1
                if gt == 'OK' and pred == 'NG':
                    over += 1
                if gt == pred:
                    true += 1
        pd_with_style = self._get_miss_over_tab(count_list, miss, over, true)
        return pd_with_style

    def show_over_miss_result(self):
        UI = SingleClassificationOverMissResultUI(self)
        return UI.show_over_miss_result()

    def export_error_to_dltp(self, dltp_path, fields=['val', 'test'], confidence=None, iou=0.5, on_select=False):
        self._check(dltp_path, on_select)
        if confidence is None:
            confidence = self.get_confidence()
        new_imgs = []
        new_infos = []
        if on_select:
            if not self.show:
                raise ValueError('not show dataset!')
            for sample in self.session.view:
                info = self.dataset.infos[sample.index]
                new_imgs.append(sample.filepath)
                new_infos.append(info)
        else:
            self._eval(fields, confidence=confidence, iou=iou, compute_map=False)
            for sample in self.fiftyone_dataset:
                if sample.eval is not None and not sample.eval:
                    info = self.dataset.infos[sample.index]
                    info['labels'] = [info['labels'][0] + ':error']
                    new_imgs.append(sample.filepath)
                    new_infos.append(info)
                elif sample.eval is not None and sample.eval:
                    info = self.dataset.infos[sample.index]
                    new_imgs.append(sample.filepath)
                    new_infos.append(info)
                else:
                    info = self.dataset.infos[sample.index]
                    info['labels'] = [info['labels'][0] + ':unknow']
                    new_imgs.append(sample.filepath)
                    new_infos.append(info)
        new_dataset = self.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)


class MultiClassificationEval(BaseEval):
    def __init__(self, dataset, show=True, show_chart=False, compute_matedata=False, _load=False, name=None, in_jupyter=None):
        if not _load:
            super().__init__(dataset, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name, in_jupyter=in_jupyter)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = EvalMultiClassifications(dataset_view, 'predictions',
                                           gt_field="ground_truth",
                                           eval_key="eval",
                                           method="simple",
                                           classes=self.labelset,
                                           )
        return results

    def to_dist(self, save_dir, fields=['val', 'test']):
        self.save_table_result(os.path.join(save_dir, 'part_table.csv'), fields=fields)
        self.save_pr_curve(os.path.join(save_dir, 'part_table.csv'), fields=fields)
        self.to_pkl(os.path.join(save_dir, 'evaluate.pkl'))
        self.export_error_to_dltp(os.path.join(save_dir, 'error.dltp'), fields=fields)

    def save_pr_curve(self, save_dir, fields=['test', 'val'], classes=None):
        self._make_dir_not_exist(save_dir)
        fig = self.show_pr_curve(fields=fields, classes=classes, show_mAP=False)
        if fig is not None:
            img = fig.to_image()
            with open(save_dir, 'wb') as f:
                f.write(img)

    def show_confusion_matrix(self, fields=['test', 'val'], confidence=None, iou=0.5):
        raise KeyError('Multi classification not support confusion_matrix')

    def get_over_miss_result(self, fields=['test', 'val'], confidence=None, iou=0.5, level='image_level'):
        raise NotImplementedError

    def show_over_miss_result(self):
        raise NotImplementedError

    def export_error_to_dltp(self, dltp_path, fields=['test', 'val'], confidence=None, iou=0.5, on_select=False):
        self._check(dltp_path, on_select)
        if confidence is None:
            confidence = self.get_confidence()
        new_imgs = []
        new_infos = []
        ground_truth_infos = self.dataset.infos.get_ground_truth_infos()
        predict_infos = self.dataset.infos.get_predict_infos()
        if on_select:
            if not self.show:
                raise ValueError('not show dataset!')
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
                    info['labels'] = [label + ':error' for label in info['labels']]
                    img = self.dataset.imgs[index]
                    new_imgs.append(img)
                    new_infos.append(info)
                else:
                    info = self.dataset.infos[index]
                    img = self.dataset.imgs[index]
                    new_imgs.append(img)
                    new_infos.append(info)
        new_dataset = self.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)


class ObjDetectionEval(BaseEval):
    def __init__(self, dataset, show=True, show_chart=False, compute_matedata=False, _load=False, name=None, in_jupyter=None):
        if not _load:
            super().__init__(dataset, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name, in_jupyter=in_jupyter)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = dataset_view.evaluate_detections("predictions",
                                                   gt_field="ground_truth",
                                                   eval_key="eval",
                                                   iou=iou,
                                                   compute_mAP=compute_map,
                                                   )
        return results


class ObjDetectionOrientedEval(BaseEval):
    def __init__(self, dataset, show=True, show_chart=False, compute_matedata=False, _load=False, name=None, in_jupyter=None):
        if not _load:
            super().__init__(dataset, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name, in_jupyter=in_jupyter)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = dataset_view.evaluate_detections("predictions",
                                                   gt_field="ground_truth",
                                                   eval_key="eval",
                                                   iou=iou,
                                                   compute_mAP=compute_map,
                                                   )
        return results


class InstanceSegmEval(BaseEval):
    def __init__(self, dataset, show=True, show_chart=False, compute_matedata=False, _load=False, name=None, in_jupyter=None):
        if not _load:
            super().__init__(dataset, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name, in_jupyter=in_jupyter)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        results = dataset_view.evaluate_detections("predictions",
                                                   gt_field="ground_truth",
                                                   eval_key="eval",
                                                   iou=iou,
                                                   compute_mAP=compute_map,
                                                   )
        return results


class SemanticSegmEval(BaseEval):
    def __init__(self, dataset, show=True, show_chart=False, compute_matedata=False, _load=False, name=None, in_jupyter=None):
        if not _load:
            super().__init__(dataset, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name, in_jupyter=in_jupyter)

    def get_confidence(self):
        return None

    def to_dist(self, save_dir, fields=['val', 'test']):
        self.save_table_result(os.path.join(save_dir, 'part_table.csv'), fields=fields)
        self.save_confusion_matrix(os.path.join(save_dir, 'confusion_matrix.png'), fields=fields)
        self.to_pkl(os.path.join(save_dir, 'evaluate.pkl'))
        self.export_error_to_dltp(os.path.join(save_dir, 'error.dltp'), fields=fields)

    def _get_eval_result(self, dataset_view, iou=0.5, compute_map=False):
        mask_targets = deepcopy(self.fiftyone_dataset.default_mask_targets)
        mask_targets[0] = 'background'
        results = dataset_view.evaluate_segmentations(
            "predictions",
            gt_field="ground_truth",
            mask_targets=mask_targets
        )
        for sample in tqdm(dataset_view, leave=False, desc='add iou to sample:', delay=1):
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
            iou = round((inter_sum + 1e-8) / (union_sum + 1e-8), 3)
            for label in self.dataset.labelset():
                if label != 'background':
                    sample[f'{label}_area'] = target_area[label]
            sample['iou'] = iou
            sample.save()
        return results

    def get_table_result(self, fields='test'):
        '''
        show_table_rusult from result
        '''
        fields = self._get_field_list(fields)
        pd_data = super().get_table_result(fields=fields)
        iou_index = get_iou_index(self.dataset_view, pd_data)
        pd_columns = pd_data.columns
        pd_index = list(pd_data.index)
        pd_index.insert(3,'iou')
        pd_data = pd.DataFrame(np.insert(pd_data.values, 3, values=iou_index, axis=0),columns=pd_columns, index=pd_index)
        return pd_data.round(2)
    
    def show_table_result(self, fields='test'):
        pd_data = self.get_table_result(fields=fields)
        display(pd_data)

    def save_table_result(self, save_dir, fields=['test', 'val']):
        pd_data = self.get_table_result(fields=fields)
        self._make_dir_not_exist(save_dir)
        pd_data.to_csv(save_dir)

    def show_confusion_matrix(self, fields=['test', 'val'], classes=None):
        '''
        show confusion_matrix from result
        '''
        fields = self._get_field_list(fields)
        if self.show:
            self.session.view = None
        self._eval(fields=fields, confidence=None, iou=None)
        plot = self.results.plot_confusion_matrix(classes)
        confusion_matrix = plot._figure.data[1]['z']
        text_size = int(100 / max(confusion_matrix.shape)) + 3
        plot._figure.data[1]['text'] = confusion_matrix
        plot._figure.data[1]['texttemplate']="%{text}"
        plot._figure.data[1]['textfont']={"size":text_size}
        plot._selectedw['text'] = confusion_matrix
        plot._selectedw['texttemplate']="%{text}"
        plot._selectedw['textfont']={"size":text_size}
        plot._widget.data[1]['text'] = confusion_matrix
        plot._widget.data[1]['texttemplate'] = "%{text}"
        plot._widget.data[1]['textfont'] = {"size":text_size}
        return plot

    def save_confusion_matrix(self, save_dir, fields=['test', 'val'], classes=None):
        self._make_dir_not_exist(save_dir)
        fig = self.show_confusion_matrix(fields=fields, classes=classes)
        img = fig._figure.to_image('png')
        with open(save_dir, 'wb') as f:
            f.write(img)

    def get_conf_dict(self):
        self.conf_dict = None
        return None

    def get_over_miss_result(self, fields=['test', 'val'], confidence=0.5, iou=0.5, level='image_level'):
        raise NotImplementedError

    def show_over_miss_result(self):
        raise NotImplementedError

    def show_pr_curve(self, fields='test', classes=None, iou=0.5, show_mAP=True, results=None):
        raise NotImplementedError

    def export_error_to_dltp(self, dltp_path, fields=['test', 'val'], confidence=None, iou=0.5, on_select=False):
        self._check(dltp_path, on_select)
        new_imgs = []
        new_infos = []
        if on_select:
            if not self.show:
                raise ValueError('not show dataset!')
            for sample in self.session.view:
                info = self.dataset.infos[sample.index]
                new_imgs.append(sample.filepath)
                new_infos.append(info)
        else:
            for sample in self.fiftyone_dataset:
                if not hasattr(sample, 'iou'):
                    continue
                if sample.iou is not None and sample.iou <= iou:
                    info = self.dataset.infos[sample.index]
                    info['labels'] = [label + ':error' for label in info['labels']]
                    new_imgs.append(sample.filepath)
                    new_infos.append(info)
                elif sample.iou is not None and sample.iou > iou:
                    info = self.dataset.infos[sample.index]
                    new_imgs.append(sample.filepath)
                    new_infos.append(info)
        new_dataset = self.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)


class AnomalyEval:
    def __init__(self, dataset, show=True, show_chart=False, compute_matedata=False, _load=False, name=None, in_jupyter=None):
        if not _load:
            classes_dataset = dataset.to_classification_dataset()
            detection_dataset = dataset.to_objdetection_dataset(ignore_box=True)
            segment_dataset = dataset.to_semantic_segm_dataset()

            self.classes_eval = SingleClassificationEval(classes_dataset, show=False, name=name)
            self.detection_eval = ObjDetectionEval(detection_dataset, show=False, name=name)
            self.segment_eval = SemanticSegmEval(segment_dataset, show=show, show_chart=show_chart, compute_matedata=compute_matedata, name=name, in_jupyter=in_jupyter)
            self.confidence_low = self.detection_eval.get_confidence()['bad']
            self.confidence_high = self.detection_eval.get_confidence()['bad']

    def to_pkl(self, save_path, save_jupyter=True):
        import pickle
        dir_path = os.path.dirname(save_path)
        save_class_dict = self.classes_eval._get_save_dict()
        save_detection_dict = self.detection_eval._get_save_dict()
        save_segment_dict = self.segment_eval._get_save_dict()
        save_dict = {'classes':save_class_dict, 'detection':save_detection_dict, 'segment':save_segment_dict, 
                    'confidence_low':self.confidence_low, 'confidence_high':self.confidence_high, 'class_name':'AnomalyEval'}
        with open(save_path, 'wb') as f:
            pickle.dump(save_dict, f)
        if save_jupyter:
            self.detection_eval._save_template_ipynb(os.path.join(dir_path, 'evaluate_template.ipynb'))

    @classmethod
    def from_pkl(cls, save_path):
        import pickle
        with open(save_path, 'rb') as f:
            save_dict = pickle.load(f)
        save_class = AnomalyEval(None, _load=True)
        save_class.classes_eval = SingleClassificationEval._from_save_dict(save_dict['classes'])
        save_class.detection_eval = ObjDetectionEval._from_save_dict(save_dict['detection'])
        save_class.segment_eval = SemanticSegmEval._from_save_dict(save_dict['segment'])
        save_class.confidence_low = save_dict['confidence_low']
        save_class.confidence_high = save_dict['confidence_high']
        return save_class
    
    def to_dist(self, save_dir, fields=['val', 'test']):
        self.save_table_result(os.path.join(save_dir, 'part_table.csv'), fields=fields)
        self.save_pr_curve(os.path.join(save_dir, 'pr_curve.png'), fields=fields)
        self.save_confusion_matrix(os.path.join(save_dir, 'confusion_matrix.png'))
        self.to_pkl(os.path.join(save_dir, 'evaluate.pkl'))
        self.export_error_to_dltp(os.path.join(save_dir, 'error.dltp'), fields=fields)

    def get_confidence(self):
        return self.detection_eval.get_confidence()

    def get_tab_result(self, fields=['test', 'val'], confidence=None):
        '''
        show_table_rusult from result
        '''
        pd_data_detection = self.detection_eval.get_table_result(fields=fields, confidence=confidence, iou=0.5)
        pd_data_segment = self.segment_eval.get_table_result(fields=fields)
        pd_data_detection['Pixel level'] = pd_data_segment['bad']
        if confidence is None:
            confidence = self.classes_eval.get_confidence()
        if self.detection_eval.dataset.infos.get_dist().keys() != 0:
            total_result = self.classes_eval.get_total_result(fields=fields, confidence=confidence)
            iou_index = get_iou_index(self.segment_eval.dataset_view, pd_data_segment)
            iou = iou_index[0].item()
            total_result['IOU'] = iou
            total_result = total_result[['Accuracy','Hamming_distance', 'IOU', 'AUROC']]
        return pd_data_detection, total_result

    def save_table_result(self, save_dir, fields=['test', 'val'], confidence=None):
        dir_path = os.path.dirname(save_dir)
        pd_data_detection, total_result = self.get_tab_result(fields=fields, confidence=confidence)
        self.detection_eval._make_dir_not_exist(save_dir)
        pd_data_detection.to_csv(save_dir)
        total_result.to_csv(os.path.join(dir_path, 'total_tab.csv'))

    def show_table_result(self, fields=['test', 'val'], confidence=None):
        '''
        show_table_rusult from result
        '''
        pd_data_detection, total_result = self.get_tab_result(fields=fields, confidence=confidence)
        display(pd_data_detection)
        display(total_result)

    def export_error_to_dltp(self, dltp_path, fields=['test', 'val'], confidence=None, iou=0.5, on_select=False):
        self.segment_eval._check(dltp_path, on_select)
        new_imgs = []
        new_infos = []
        if on_select:
            if not self.segment_eval.show:
                raise ValueError('not show dataset!')
            for sample in self.segment_eval.session.view:
                info = self.segment_eval.dataset.infos[sample.index]
                new_imgs.append(sample.filepath)
                new_infos.append(info)
        else:
            for sample in self.segment_eval.fiftyone_dataset:
                true = sample.is_ground_truth_background
                conf = sample.conf
                if true and conf>self.confidence_low or not true and conf<self.confidence_high: 
                    info = self.segment_eval.dataset.infos[sample.index]
                    info['labels'] = [label + ':error' for label in info['labels']]
                    new_imgs.append(sample.filepath)
                    new_infos.append(info)
                else:
                    info = self.segment_eval.dataset.infos[sample.index]
                    new_imgs.append(sample.filepath)
                    new_infos.append(info)
        new_dataset = self.segment_eval.dataset.__class__(new_imgs, new_infos)
        new_dataset.to_dltp(dltp_path)

    def show_over_miss_result(self):
        UI = AnomalyOverMissResultUI(self.detection_eval)
        return UI.show_over_miss_result()

    def show_pr_curve(self, fields=['test', 'val'], classes=None, show_mAP=True):
        return self.detection_eval.show_pr_curve(fields=fields, classes=classes, show_mAP=show_mAP, results=None)

    def save_pr_curve(self, save_dir, fields=['test', 'val'], classes=None):
        self.detection_eval._make_dir_not_exist(save_dir)
        fig = self.show_pr_curve(fields=fields, classes=classes, show_mAP=False)
        if fig is not None:
            img = fig.to_image()
            with open(save_dir, 'wb') as f:
                f.write(img)

    def save_confusion_matrix(self, save_dir):
        self.detection_eval._make_dir_not_exist(save_dir)
        UI = AnomalyConfusionUI(self)
        fig = UI.get_fig(x=UI.split_selector.value, y=UI.slider.value)
        img = fig.to_image('png')
        with open(save_dir, 'wb') as f:
            f.write(img)

    def show_confusion_matrix(self):
        UI = AnomalyConfusionUI(self)
        weight = UI.get_weight()
        return weight
