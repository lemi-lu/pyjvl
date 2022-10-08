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
        self.conf_dict = {}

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

    def get_over_miss_result(self, fields=['test', 'val'], confidence=0.5, iou=0.5, level='image_level'):
        from pyjvl.core.utilities.box import calc_box_iou, calc_rot_box_iou
        from pyjvl.core.utilities.region import calc_polygon_iou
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

    def show_over_miss_result(self):
        import ipywidgets as widgets
        from ipywidgets import interact, interactive, VBox, HBox, Layout
        import pandas as pd

        pd.set_option("display.max_columns", 100)

        def get_confidence_tab():
            confidence_tab = pd.DataFrame(confidence_dict, index=['confidence'])
            display(setup_ui(confidence_tab))

        def get_slider(name, value=0.5, min_max=(0,1)):
            slider = widgets.FloatSlider(
            value=value,
            min=min_max[0],
            max=min_max[1],
            step=0.01,
            description=name,
            disabled=False,
            continuous_update=False,
            orientation='horizontal',
            readout=True,
            readout_format='.2f',
            )
            return slider

        def setup_ui(tab):
            out = widgets.Output()
            with out:
                display(tab)
            return out

        def change_split(x):
            global fields
            if x['name'] == 'label':
                if x['new'] != 'Val and Test':
                    fields =  x['new'].lower()
                else:
                    fields = ['test', 'val']
                tab_show.update()

        def change_level(x):
            global level
            if x['name'] == 'label':
                if x['new'] == 'image level':
                    level = 'image_level'
                elif x['new'] == 'count level':
                    level = 'obj_count'
                else:
                    level = 'obj_iou'
                tab_show.update()

        def change_label(x):
            display(widgets_list[label_set.index(x)])

        def change_iou(x):
            global iou
            if x['name'] == 'value':
                iou = total_iou_widget.value
                tab_show.update()

        def change_tab():
            tab = self.get_over_miss_result(fields, confidence = confidence_dict, iou = iou, level=level)
            tab = setup_ui(tab)
            display(tab)

        def change_confidence(x):
            if x['name'] == '_property_lock' and len(x['new'])!=0:
                name = x['owner'].description
                confidence_dict[name] = x['new']['value']
                tab_show.update()
                confidence_tab_show.update()

        def add_conf(x):
            for label in confidence_dict.keys():
                new_value = min(confidence_dict[label] + total_confidence_widget.value, 1)
                widgets_list[label_set.index(label)].value = new_value
                confidence_dict[label] = new_value
            tab_show.update()
            confidence_tab_show.update()
            
        def sub_conf(x):
            for label in confidence_dict.keys():
                new_value = max(confidence_dict[label] - total_confidence_widget.value, 0)
                widgets_list[label_set.index(label)].value = new_value
                confidence_dict[label] = new_value
            tab_show.update()
            confidence_tab_show.update()

        global widgets_list
        global confidence_dict
        global label_set
        global iou
        global fields
        global level

        confidence_dict = self.get_conf_dict()
        label_set = self.labelset
        iou = 0.5
        fields = ['test']
        level = 'image_level'

        widgets_list = []
        for label in label_set:
            temp = get_slider(label, confidence_dict[label])
            temp.observe(change_confidence)
            widgets_list.append(temp)

        split_selector = widgets.ToggleButtons(
            options=['Train', 'Val', 'Test', 'Val and Test'],
            description='split_type:',
            value = 'Test',
            disabled=False,
            button_style='', # 'success', 'info', 'warning', 'danger' or ''
        )

        level_selector = widgets.ToggleButtons(
            options=['image level', 'count level', 'iou level'],
            value = 'image level',
            description='level:',
            disabled=False,
            button_style='', # 'success', 'info', 'warning', 'danger' or ''
        )
        
        add_button = widgets.Button(
            description='+',
            disabled=False,
            button_style='', # 'success', 'info', 'warning', 'danger' or ''
            tooltip='add score',
            layout=Layout(height='auto', width='60px'),
        )

        subtract_button = widgets.Button(
            description='-',
            disabled=False,
            button_style='', # 'success', 'info', 'warning', 'danger' or ''
            tooltip='subtract score',
            layout=Layout(height='auto', width='60px'),
        )
        
        split_selector.style.button_width = '92px'
        level_selector.style.button_width = '124px'
        
        total_confidence_widget = get_slider('scale', value = 0.01, min_max=(0,0.1))
        total_iou_widget = get_slider('iou')
        tab_show = interactive(change_tab)
        confidence_tab_show = interactive(get_confidence_tab)

        total_iou_widget.observe(change_iou)
        dropdown = widgets.Dropdown(options=self.labelset)
        dropdown_interact = interactive(change_label, x = dropdown)
        split_selector.observe(change_split)
        level_selector.observe(change_level)
        add_button.on_click(add_conf)
        subtract_button.on_click(sub_conf)

        part1 = HBox([total_confidence_widget, add_button, subtract_button])
        part2 = VBox([split_selector, level_selector, total_iou_widget, part1, dropdown_interact])
        part3 = HBox([part2, tab_show])
        return VBox([confidence_tab_show, part3])

    def show_confusion_matrix(self, fields='test', confidence=0.5, iou=0.5, classes=None):
        '''
        show confusion_matrix from result
        '''
        self._eval(fields, confidence, iou)
        self.session.view = self.dataset_view
        plot = self.results.plot_confusion_matrix(classes)
        plot.show()
        self.session.plots.attach(plot)

    def get_conf_dict(self):
        plot = self.show_pr_curve(fields=['test', 'val'], classes=None, iou=0.5, show_mAP=False)
        return self.conf_dict

    def show_pr_curve(self, fields='test', classes=None, iou=0.5, show_mAP=True):
        '''
        show pr_curve from result
        '''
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

        fields = self._get_field_list(fields)
        if classes is None:
            classes = self._filter_class_list(fields)
        conf_dict = {}
        if len(classes) != 0:
            self._eval(fields, iou=iou, compute_map=True)
            plot = self.results.plot_pr_curves(classes=classes, iou_thresh=iou)
            AP_list = []
            for data in plot._figure.to_dict()['data']:
                name = data['name']
                match = re.match('.*\(AP = (.*)\)',name)
                AP = float(match.group(1))
                name = data['name'].split()[0]
                if AP>=0.2:
                    conf = get_best_conf(data)
                else:
                    conf = 0.5
                conf_dict[name] = conf
                AP_list.append(AP)
            AP_list = np.array(AP_list)
            if show_mAP:
                print('mAP:', np.mean(AP_list))
        else:
            plot = None
        self.session.view = self.dataset_view
        for label in self.labelset:
            if label not in conf_dict.keys():
                conf_dict[label] = 0.5
        self.conf_dict = conf_dict
        return plot

    def sort_by(self, key, reverse=True):
        self.session.view = self.session.view.sort_by(key, reverse=reverse)

    def _check(self, dltp_path, on_selelct=False):
        if self.session.dataset is None:
            raise ValueError("No dataset!")
        if os.path.exists(dltp_path):
            os.remove(dltp_path)
        if on_selelct:
            if self.session.view is None:
                raise ValueError('No views are selected')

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

    def show_pr_curve(self, fields='test', classes=None, iou=0.5, show_mAP=True):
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
        if show_mAP:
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
