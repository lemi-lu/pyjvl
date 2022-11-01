'''
Copyright (C) 2022 JABIL

'''
import numpy as np
import sklearn
import numpy as np
from tqdm.autonotebook import tqdm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigs
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import hamming_loss
from sklearn.metrics import roc_auc_score

__all__ = ['get_iou_index', 'GlobalMetric', 'EvalMultiClassifications']


class GlobalMetric(object):
    '''
    Classification task global index evaluator
    '''
    def __init__(self,pred, ground_truth, labelset):
        self.pred = pred
        self.ground_truth = ground_truth
        self.labelset=labelset
 
    def accuracy_mean(self,threash=0.5):
        '''
        The average of each class of accuracy
        '''
        y_pred =self.pred
        y_true = self.ground_truth
        if type(threash) is dict:
            for index, label in enumerate(self.labelset):
                y_pred[:, index] = np.where(y_pred[:, index]>threash[label],1,0)
        else:
            y_pred=np.where(y_pred>threash,1,0)
        accuracy_list = []
        for i in tqdm(range(y_true.shape[1]), leave=False, desc='calc accuracy:', delay=1):
            accuracy=accuracy_score(y_true[:, i],y_pred[:, i])
            accuracy_list.append(accuracy)
        accuracy = np.mean(np.array(accuracy_list)).item()
        return accuracy

    def accuracy_multiclass(self):
        '''
        The overall accuracy when only the highest confidence category is taken
        '''
        y_pred =self.pred
        y_true = self.ground_truth     
        accuracy=accuracy_score(np.argmax(y_pred,1),np.argmax(y_true,1))
        return accuracy

    def hamming_distance(self,threash=0.5):
        '''
        hamming distance
        '''
        y_pred =self.pred
        y_true = self.ground_truth
        if type(threash) is dict:
            for index, label in enumerate(self.labelset):
                y_pred[:, index] = np.where(y_pred[:, index]>threash[label],1,0)
        else:
            y_pred=np.where(y_pred>threash,1,0)
        return hamming_loss(y_true,y_pred)

    def AUROC(self):
        '''
        AUROC (Area Under the Receiver Operating Characteristic curve)
        '''
        y_pred =self.pred
        y_true = self.ground_truth
        row, col = y_true.shape
        temp = []
        ROC = 0
        for i in tqdm(range(col), leave=False, desc='calc AUROC:', delay=1):
            ROC = roc_auc_score(y_true[:,i], y_pred[:,i], average='micro', sample_weight=None)
            temp.append(ROC)
        for i in range(col):
            ROC += float(temp[i])
        return ROC/(col+1)

    def macroAUROC(self):
        '''
        macroAUROC (Avoid category imbalance)
        '''
        y_pred =self.pred
        y_true = self.ground_truth
        num_instance, num_class = y_pred.shape
        count = np.zeros((num_class,1))
        num_P_instance = np.zeros((num_class,1))
        num_N_instance = np.zeros((num_class,1))
        auc = np.zeros((num_class,1))
        count_valid_label = 0
        for i in tqdm(range(num_class), leave=False, desc='calc macroAUROC:', delay=1): #第i类
            num_P_instance[i,0] = sum(y_true[:,i] == 1)
            num_N_instance[i,0] = num_instance - num_P_instance[i,0]
            if num_P_instance[i,0] == 0 or num_N_instance[i,0] == 0:
                auc[i,0] = 0
                count_valid_label = count_valid_label + 1
            else:
                temp_P_Outputs = np.zeros((int(num_P_instance[i,0]), num_class))
                temp_N_Outputs = np.zeros((int(num_N_instance[i,0]), num_class))
                temp_P_Outputs[:,i] = y_pred[y_true[:,i]==1,i]
                temp_N_Outputs[:,i] = y_pred[y_true[:,i]==0,i]    
                for m in range(int(num_P_instance[i,0])):
                    for n in range(int(num_N_instance[i,0])):
                        if(temp_P_Outputs[m,i] > temp_N_Outputs[n,i] ):
                            count[i,0] = count[i,0] + 1
                        elif(temp_P_Outputs[m,i] == temp_N_Outputs[n,i]):
                            count[i,0] = count[i,0] + 0.5
                
                auc[i,0] = count[i,0]/(num_P_instance[i,0]*num_N_instance[i,0])  
        macroAUROC = sum(auc)/(num_class-count_valid_label)
        return macroAUROC.item()


def get_iou_index(dataview, report_dataframe):
    report_dataframe = report_dataframe.T
    labelset = list(report_dataframe.index)[:-3]
    inter_dict = {}
    union_dict = {}
    inter_sum = 0
    union_sum = 0
    for label in labelset:
        inter_dict[label] = []
        union_dict[label] = []

    for sample in tqdm(dataview, leave=False, desc='calc IOU:', delay=1):
        mask = sample.ground_truth.mask
        mask_target = sample.predictions.mask
        for index in range(1, len(labelset) + 1):
            item = labelset[index-1]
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

    iou_array = np.array(list(iou_dict.values()))
    support_array = report_dataframe.loc[:, 'support'].to_numpy()[:-3]
    macro_avg = np.mean(iou_array)
    weighted_avg = np.sum(iou_array * support_array / (np.sum(support_array)+1e-12))
    micro_avg = inter_sum / (union_sum + 1e-12)
    iou_index = np.concatenate((iou_array, np.array([macro_avg, weighted_avg, micro_avg])))
    return iou_index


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
        conf_list = []
        for confidence in range(100):
            confidence = confidence / 100
            TP, FP, FN = self.get_statistic(ground_truth_array, predictions_array, confidence)
            precision, recall, f1 = self.get_pr(TP, FP, FN)
            precision_list.append(precision)
            recall_list.append(recall)
            conf_list.append([confidence] * len(self.labelset))
        precision_list = np.array(precision_list)
        recall_list = np.array(recall_list)
        conf_list = np.array(conf_list)
        return precision_list, recall_list, conf_list

    def plot_pr_curves(self, classes=None, iou_thresh=0.5):
        import plotly.graph_objects as go
        precision_list, recall_list, conf_list = self.get_pr_list()
        labelset = self.classes
        if classes is None:
            classes = labelset
        fig = go.Figure()
        for cls in classes:
            cls_index = labelset.index(cls)
            x = recall_list[:, cls_index]
            y = precision_list[:, cls_index]
            x = np.concatenate([np.array([1]), x, np.array([0])])
            y = np.concatenate([np.array([0]), y, np.array([1])])
            AP = self.AP(y, x)
            customdata = conf_list[:, cls_index]
            customdata = np.concatenate([np.array([0]), customdata, np.array([1])])
            text = np.array([cls] * (len(x) + 2))
            hovertemplate = '<b>class: %{text}</b><br>recall: %{x:.3f}<br>precision: %{y:.3f}<br>threshold: %{customdata:.3f}<extra></extra>'
            trace = go.Scatter(x=x, y=y, name=f'{cls} (AP = {AP})', customdata=customdata, text=text, hovertemplate=hovertemplate)
            fig.add_trace(trace)
            fig.update_layout(xaxis=dict(title="Recall", range=(0,1)), yaxis=dict(title="Precision", range=(0,1)),
                             width=800, height=450, margin = dict(l=200, r=10, b=20, t=20, pad=0),)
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
        return round(AP,4)

    def mAP(self):
        precision_list, recall_list, conf_list = self.get_pr_list()
        ap_list = []
        for i in range(len(self.classes)):
            p_list = precision_list[:, i]
            r_list = recall_list[:, i]
            AP = self.AP(p_list, r_list)
            ap_list.append(AP)
        return np.mean(np.array(ap_list))
