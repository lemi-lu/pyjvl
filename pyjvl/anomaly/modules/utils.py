import numpy as np
import torch
import math
from sklearn.metrics import f1_score, accuracy_score, recall_score


def get_precent_mask(tensor, precent=0.999):
    tensor = tensor.detach().cpu().numpy()
    mask = np.zeros_like(tensor)
    flattened_tensor = tensor.flatten()
    percentile = np.percentile(flattened_tensor, precent * 100)
    mask[tensor > percentile] = 1
    mask = torch.Tensor(mask)
    return mask


def lr_decay_last_percent(optimizer, epoch, total_epochs, decay_rate=0.1, last_percent=0.05):
    last_epochs = math.ceil(total_epochs * last_percent)  # 最后一定百分比的 epoch 数
    if epoch > total_epochs - last_epochs:  # 在最后一定百分比的 epoch 中
        for param_group in optimizer.param_groups:
            param_group['lr'] *= decay_rate  # 学习率衰减为原来的 decay_rate 倍


def find_best_threshold(target, score):
    """
    计算最佳分类阈值和对应的F1指标值、准确率和召回率

    参数：
        - target: numpy数组，表示目标类别，取值为0或1
        - score: numpy数组，表示分数，可以是概率值或者其他评分值

    返回：
        - best_threshold: float，最佳分类阈值
        - best_f1_score: float，最佳分类阈值下的F1指标值
        - best_accuracy: float，最佳分类阈值下的准确率
        - best_recall: float，最佳分类阈值下的召回率
    """
    # 获取所有可能的阈值
    thresholds = np.unique(score)
    best_threshold = None
    best_f1_score = 0.0
    best_accuracy = 0.0
    best_recall = 0.0

    # 遍历所有阈值
    for threshold in thresholds:
        # 将score根据阈值进行二分类
        predicted = np.where(score >= threshold, 1, 0)
        # 计算对应阈值下的F1指标值、准确率和召回率
        f1 = f1_score(target, predicted)
        accuracy = accuracy_score(target, predicted)
        recall = recall_score(target, predicted)
        # 更新最佳阈值和指标值
        if f1 > best_f1_score:
            best_f1_score = f1
            best_threshold = threshold
            best_accuracy = accuracy
            best_recall = recall

    return best_threshold, best_f1_score, best_accuracy, best_recall
