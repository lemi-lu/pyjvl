'''
Copyright (C) 2022 JABIL

'''
from abc import abstractmethod
from typing import List, Dict

import torch
from torch import nn

from .post_processing import multiclass_nms_rotated


class RotateDetectionHead(nn.Module):

    def __init__(self,
                 box_score_thresh=0.05,
                 box_nms_thresh=0.5,
                 box_detections_per_img=100):

        super().__init__()

        self.box_score_thresh = box_score_thresh
        self.box_nms_thresh = box_nms_thresh
        self.box_detections_per_img = box_detections_per_img

    def decode_outputs(self, outputs):
        """
        Args:
            outputs (Union(List[nn.Tensor], nn.Tensor): head forward outputs
        """
        return outputs

    @abstractmethod
    def loss(self, outputs, labels) -> Dict:
        """
        Args:
            outputs (Union(List[nn.Tensor], nn.Tensor): head forward outputs
            labels: targets
        """
        pass

    def postprocess_detections(self, pred, image_shapes):
        return self.post_process(pred, image_shapes,
                                 self.box_score_thresh,
                                 self.box_nms_thresh,
                                 self.box_detections_per_img)

    @classmethod
    def post_process(cls, pred, image_shapes, box_score_thresh, box_nms_thresh, box_detections_per_img):

        all_boxes = []
        all_scores = []
        all_labels = []

        for pred_i, image_shape in zip(pred, image_shapes):
            boxes = pred_i[:, :5]  # (n, 5)
            scores = pred_i[:, 6:] * pred_i[:, 5:6]  # (n, #class)

            boxes, scores, labels = multiclass_nms_rotated(boxes, scores, box_score_thresh,
                                                           box_nms_thresh, box_detections_per_img)

            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)

        # return all_boxes, all_scores, all_labels
        result = torch.jit.annotate(List[Dict[str, torch.Tensor]], [])
        num_images = len(all_boxes)
        for i in range(num_images):
            result.append(
                {
                    "boxes": all_boxes[i],
                    "labels": all_labels[i],
                    "scores": all_scores[i],
                }
            )
        return result
