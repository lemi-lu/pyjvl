from typing import Any, Optional, List, Dict

import sklearn.metrics
import torch
from torch import Tensor
from torchmetrics.metric import Metric


class MissingOverkill(Metric):
    is_differentiable: bool = False
    higher_is_better: Optional[bool] = None
    full_state_update: bool = True

    num_true_ok: Tensor
    num_ok_pred_ng: Tensor
    num_true_ng: Tensor
    num_ng_pred_ok: Tensor
    total_num: Tensor

    def __init__(self, score_threshold=0.1, beta=None, **kwargs):
        """
        Args:
            score_threshold (float):
                Used to determine positive and negative samples, Value range 0-1.
            beta (Union(float, List[float]):
                If omission and overkill are equally important, beta should be 1,
                while if miss is more important, beta should be less than 1 and vice versa.
                If a list is passed in, all F-scores will be calculated. Default [0.5, 1, 2]
        """
        super().__init__(**kwargs)

        self.score_threshold = score_threshold
        if beta is None:
            self.beta = [0.5, 1, 2]
        if type(beta) == float:
            self.beta = [beta]

        self.num_true_ok = torch.zeros(1)
        self.num_ok_pred_ng = torch.zeros(1)
        self.num_true_ng = torch.zeros(1)
        self.num_ng_pred_ok = torch.zeros(1)
        self.total_num = torch.zeros(1)

        # self.add_state("num_true_ok", default=torch.zeros(1), dist_reduce_fx=None)
        # self.add_state("num_ok_pred_ng", default=torch.zeros(1), dist_reduce_fx=None)
        # self.add_state("num_true_ng", default=torch.zeros(1), dist_reduce_fx=None)
        # self.add_state("num_ng_pred_ok", default=torch.zeros(1), dist_reduce_fx=None)
        # self.add_state("total_num", default=torch.zeros(1), dist_reduce_fx=None)
        self.ng_scores = []
        self.ok_scores = []

    def update(self, preds: List[Dict[str, Tensor]], targets: List[Dict[str, Tensor]]) -> None:
        for idx, (pred, target) in enumerate(zip(preds, targets)):
            max_score = 0. if len(pred["scores"]) == 0 else max(pred["scores"])
            if len(target["labels"]) == 0:
                self.ok_scores.append(float(max_score))
                self.num_true_ok += 1
                if max_score >= self.score_threshold:
                    self.num_ok_pred_ng += 1
            else:
                self.ng_scores.append(float(max_score))
                self.num_true_ng += 1
                if max_score < self.score_threshold:
                    self.num_ng_pred_ok += 1
            self.total_num += 1

    def compute(self) -> Any:
        not_missing_rate = 1 - self.num_ng_pred_ok / self.num_true_ng
        not_overkill_rate = 1 - self.num_ok_pred_ng / self.num_true_ok
        metrics = {f"missing_count_{self.score_threshold}": self.num_ng_pred_ok,
                   f"overkill_count_{self.score_threshold}": self.num_ok_pred_ng,
                   }

        for beta in self.beta:
            beta_square = beta ** 2
            metrics[f"f{beta}"] = ((1 + beta_square) * (not_missing_rate * not_overkill_rate)
                                   / (beta_square * not_missing_rate + not_overkill_rate))

        if len(self.ok_scores) == 0 or len(self.ng_scores) == 0:
            metrics["auc"] = 0.0
        else:
            true_mask = [1] * len(self.ng_scores) + [0] * len(self.ok_scores)
            pred_scores = self.ng_scores + self.ok_scores
            auc = sklearn.metrics.roc_auc_score(true_mask, pred_scores)
            metrics["auc"] = auc

        return metrics

    def reset(self) -> None:
        self.num_true_ok = torch.zeros(1)
        self.num_ok_pred_ng = torch.zeros(1)
        self.num_true_ng = torch.zeros(1)
        self.num_ng_pred_ok = torch.zeros(1)
        self.total_num = torch.zeros(1)
        self.ng_scores = []
        self.ok_scores = []

