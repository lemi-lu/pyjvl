'''
Copyright (C) 2022 JABIL

'''
import numpy as np

__all__ = ['add_iou_columns', 'EvalMultiClassifications']


def add_iou_columns(dataview, report_dataframe):
    labelset = list(report_dataframe.columns)[:-3]
    inter_dict = {}
    union_dict = {}
    inter_sum = 0
    union_sum = 0
    for label in labelset:
        inter_dict[label] = []
        union_dict[label] = []

    for sample in dataview:
        mask = sample.ground_truth.mask
        mask_target = sample.predictions.mask
        for index, item in enumerate(labelset):
            mask_temp = np.zeros_like(mask)
            mask_target_temp = np.zeros_like(mask)
            mask_temp[mask == index] = 1
            mask_target_temp[mask_target == index] = 1
            inter = mask_temp * mask_target_temp
            union = np.sum(mask_temp + mask_target_temp - inter)
            inter = np.sum(inter)
            inter_sum += inter
            union_sum += union
            inter_dict[item].append(inter)
            union_dict[item].append(union)

    iou_dict = {}
    for label in labelset:
        iou_dict[label] = np.sum(np.array(inter_dict[label])) / np.sum(np.array(union_dict[label]))

    iou_array = np.array(list(iou_dict.values())[1:])
    support_array = report_dataframe.loc[:, 'support'].to_numpy()[:-3]
    macro_avg = np.mean(iou_array)
    weighted_avg = np.sum(iou_array * support_array / np.sum(support_array))
    micro_avg = inter_sum / union_sum
    iou_column = np.concatenate((iou_array, np.array([macro_avg, weighted_avg, micro_avg])))
    report_dataframe.insert(loc=3, column='iou', value=iou_column)
    return report_dataframe


class EvalMultiClassifications:
    def __init__(self, dataset_view, predictions,
                 gt_field="ground_truth",
                 eval_key="eval",
                 method="simple",
                 classes=None, ):
        self.dataset_view = dataset_view
        self.predictions = predictions
        self.gt_field = gt_field
        self.eval_key = eval_key
        self.method = method
        self.classes = classes
        self.labelset = dataset_view.classes['ground_truth']

    def get_class_array(self):
        ground_truth_array = []
        predictions_array = []
        for sample in self.dataset_view:
            ground_truth_one_hot = np.zeros(len(self.labelset))
            predictions_one_hot = np.zeros(len(self.labelset))
            ground_truth = sample.ground_truth
            predictions = sample.predictions
            if ground_truth.__class__.__name__ == 'Classification':
                ground_truth_one_hot[self.labelset.index(ground_truth.label)] = ground_truth.confidence
                predictions_one_hot = np.exp(predictions.logits)
            else:
                for i in ground_truth.classifications:
                    ground_truth_one_hot[self.labelset.index(i.label)] = i.confidence
                for i in predictions.classifications:
                    predictions_one_hot[self.labelset.index(i.label)] = i.confidence
            ground_truth_array.append(ground_truth_one_hot)
            predictions_array.append(predictions_one_hot)
        ground_truth_array = np.array(ground_truth_array)
        predictions_array = np.array(predictions_array)
        return ground_truth_array, predictions_array

    def get_statistic(self, ground_truth_array, predictions_array, confidence=0.0):
        TP = np.zeros_like(ground_truth_array)
        TP[np.logical_and(ground_truth_array == 1, predictions_array > confidence)] = 1
        TP = np.sum(TP, axis=0)
        FP = np.zeros_like(ground_truth_array)
        FP[np.logical_and(ground_truth_array == 0, predictions_array > confidence)] = 1
        FP = np.sum(FP, axis=0)
        FN = np.zeros_like(ground_truth_array)
        FN[np.logical_and(ground_truth_array == 1, predictions_array <= confidence)] = 1
        FN = np.sum(FN, axis=0)
        return TP, FP, FN

    def get_pr(self, TP, FP, FN):
        precision = np.around(TP / (TP + FP + 1e-8), 3)
        recall = np.around(TP / (TP + FN + 1e-8), 3)
        f1 = np.around(2 * TP / (2 * TP + FP + FN + 1e-8), 3)
        return precision, recall, f1

    def report(self):
        from copy import deepcopy
        ground_truth_array, predictions_array = self.get_class_array()
        TP, FP, FN = self.get_statistic(ground_truth_array, predictions_array, 0)
        support = np.sum(ground_truth_array, axis=0)
        precision, recall, f1 = self.get_pr(TP, FP, FN)

        tab = np.concatenate([precision[None, :], recall[None, :], f1[None, :], support[None, :]]).T
        support_sum = np.sum(tab[:, -1])
        macro_avg = tab.mean(axis=0)
        macro_avg[-1] = support_sum
        weighted_avg = np.sum(tab * tab[:, -1][:, None] / support_sum, axis=0)
        weighted_avg[-1] = support_sum
        precision_micro = np.around(np.sum(TP) / (np.sum(TP) + np.sum(FP) + 1e-8), 3)
        recall_micro = np.around(np.sum(TP) / (np.sum(TP) + np.sum(FN) + 1e-8), 3)
        f1_micro = np.around(2 * np.sum(TP) / (2 * np.sum(TP) + np.sum(FP) + np.sum(FN) + 1e-8), 3)
        micro_avg = np.array([precision_micro, recall_micro, f1_micro, support_sum])

        out_tab = np.concatenate([tab, micro_avg[None, :], macro_avg[None, :], weighted_avg[None, :]], axis=0)
        label_set = deepcopy(self.labelset)

        if 'background' in label_set:
            label_set.remove('background')
        label_set += ['micro avg', 'macro avg', 'weighted avg']
        column = ['precision', 'recall', 'f1-score', 'support']
        report_dict = {}
        for label_index, label in enumerate(label_set):
            if label not in report_dict.keys():
                report_dict[label] = {}
            for col_index, col in enumerate(column):
                report_dict[label][col] = out_tab[label_index][col_index]
        return report_dict

    def plot_confusion_matrix(self):
        raise ValueError('MultiClassification not support confusion_matrix')

    def get_pr_list(self):
        ground_truth_array, predictions_array = self.get_class_array()
        precision_list = []
        recall_list = []
        for confidence in range(100):
            confidence = confidence / 100
            TP, FP, FN = self.get_statistic(ground_truth_array, predictions_array, confidence)
            precision, recall, f1 = self.get_pr(TP, FP, FN)
            precision_list.append(precision)
            recall_list.append(recall)
        precision_list = np.array(precision_list)
        recall_list = np.array(recall_list)
        return precision_list, recall_list

    def plot_pr_curves(self, classes=None):
        import plotly.graph_objects as go
        precision_list, recall_list = self.get_pr_list()
        labelset = self.classes
        if classes is None:
            classes = labelset
        fig = go.Figure()
        for cls in classes:
            cls_index = labelset.index(cls)
            x = recall_list[:, cls_index]
            y = precision_list[:, cls_index]
            trace = go.Scatter(x=x, y=y, name=cls)
            fig.add_trace(trace)
        return fig

    def AP(self, p_list, r_list):
        r_start = None
        AP = 0
        for r, p in zip(r_list, p_list):
            if r_start is None:
                r_start = r
                continue
            if r_start != r:
                AP += abs(r - r_start) * p
            r_start = r
        return AP

    def mAP(self):
        precision_list, recall_list = self.get_pr_list()
        ap_list = []
        for i in range(len(self.classes)):
            p_list = precision_list[:, i]
            r_list = recall_list[:, i]
            AP = self.AP(p_list, r_list)
            ap_list.append(AP)
        return np.mean(np.array(ap_list))
