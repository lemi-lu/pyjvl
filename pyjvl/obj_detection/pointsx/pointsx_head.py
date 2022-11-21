'''
Copyright (C) 2022 JABIL

'''
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.jit.annotations import List, Dict
from torchvision.ops.deform_conv import DeformConv2d

__all__ = ["PointsXHead"]

from ..utils import xywh2xyxy, bboxes_iou
from ..core.blocks import BaseConv, DWConv
from ..core.losses import IOUloss
from .points_to_bbox import TRANSFORM_METHODS
from ...core.registry import Registry

@torch.no_grad()
#@torch.jit.script
def _dark_trik(obj_preds, cls_preds, fg_masks, cls_targets):
    mark_scores = obj_preds[fg_masks]
    if len(mark_scores) == 0:
        return torch.ones_like(obj_preds)
    mask = torch.zeros_like(obj_preds)  # In the middle region maybe wrong or missing labels, ignore its.

    cls_targets = cls_targets.argmax(dim=-1)
    prefer = cls_preds.argmax(dim=-1)
    for cls_target in cls_targets:
        prefer_cls_mask = prefer == cls_target
        mark_scores = obj_preds[prefer_cls_mask] # Get scores for current class.
        if len(mark_scores) == 0:
            continue
        max_mark_scores = mark_scores.max()      # The max score for current class.
        cluster = mask[prefer_cls_mask]
        cluster[mark_scores < max_mark_scores * 0.1] = 1
        cluster[mark_scores > max_mark_scores * 0.8] = 1
        mask[prefer_cls_mask] = cluster
    mask[fg_masks] = 1
    return mask


class PointsXHead(nn.Module):
    transform_methods: Registry = TRANSFORM_METHODS

    def __init__(
            self,
            in_channels,
            num_classes,
            feature_names,
            featmap_strides,
            width=1.0,
            act="lrelu",
            depthwise=False,
            transform_method="moment",
            num_points=9,
            conv_stacks=2,
            feature_channels=256,
            box_score_thresh=0.05,
            box_nms_thresh=0.5,
            box_detections_per_img=100,
            loss_iou_w=5.0,
            loss_obj_w=1.0,
            loss_cls_w=1.0,
            use_l1=False
    ):
        """
        Args:
            act (str): activation type of conv. Defalut value: "silu".
            depthwise (bool): whether apply depthwise conv in conv branch. Defalut value: False.
        """
        super().__init__()

        self.n_anchors = 1
        self.num_classes = num_classes
        self.feature_names = feature_names
        self.strides = featmap_strides
        self.decode_in_inference = True  # for deploy, set to False
        self.num_points = num_points
        self.feature_channels = feature_channels
        self.conv_stacks = conv_stacks
        self.transform_method = self.transform_methods.get(transform_method)()

        self.box_score_thresh = box_score_thresh
        self.box_nms_thresh = box_nms_thresh
        self.box_detections_per_img = box_detections_per_img
        self.loss_iou_w = loss_iou_w
        self.loss_obj_w = loss_obj_w
        self.loss_cls_w = loss_cls_w

        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()

        self.cls_inits = nn.ModuleList()
        self.obj_inits = nn.ModuleList()

        self.refine_inits = nn.ModuleList()
        self.refine_preds = nn.ModuleList()

        self.stems = nn.ModuleList()
        Conv = DWConv if depthwise else BaseConv

        for i in range(len(in_channels)):
            self.stems.append(
                BaseConv(
                    in_channels=int(in_channels[i] * width),
                    out_channels=int(self.feature_channels * width),
                    ksize=1,
                    stride=1,
                    act=act,
                )
            )
            self.cls_convs.append(
                nn.Sequential(
                    *[
                        Conv(
                            in_channels=int(self.feature_channels * width),
                            out_channels=int(self.feature_channels * width),
                            ksize=3,
                            stride=1,
                            act=act,
                        )
                        for _ in range(self.conv_stacks)]
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    *[
                        Conv(
                            in_channels=int(self.feature_channels * width),
                            out_channels=int(self.feature_channels * width),
                            ksize=3,
                            stride=1,
                            act=act,
                        ) for _ in range(self.conv_stacks)]
                )
            )
            self.refine_inits.append(
                DeformConv2d(int(self.feature_channels * width),
                             int(self.feature_channels * width),
                             kernel_size=3, padding=1,
                             groups=int(self.feature_channels * width))
            )
            self.cls_inits.append(
                DeformConv2d(int(self.feature_channels * width),
                             int(self.feature_channels * width),
                             kernel_size=3, padding=1,
                             groups=int(self.feature_channels * width))
            )
            self.obj_inits.append(
                DeformConv2d(int(self.feature_channels * width),
                             int(self.feature_channels * width),
                             kernel_size=3, padding=1,)
            )
            self.refine_preds.append(
                nn.Conv2d(
                    in_channels=int(self.feature_channels * width),
                    out_channels=4,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            self.cls_preds.append(
                nn.Conv2d(
                    in_channels=int(self.feature_channels * width),
                    out_channels=self.n_anchors * self.num_classes,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            self.reg_preds.append(
                nn.Conv2d(
                    in_channels=int(self.feature_channels * width),
                    out_channels=2 * self.num_points,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            self.obj_preds.append(
                nn.Conv2d(
                    in_channels=int(self.feature_channels * width),
                    out_channels=self.n_anchors * 1,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )

        self.use_l1 = use_l1
        self.l1_loss = nn.L1Loss(reduction="none")
        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")
        self.iou_loss = IOUloss(reduction="none")
        self.grids = [torch.zeros(1)] * len(in_channels)

    def initialize_biases(self, prior_prob):
        for conv in self.cls_preds:
            b = conv.bias.view(self.n_anchors, -1)
            b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
            conv.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)

        for conv in self.obj_preds:
            b = conv.bias.view(self.n_anchors, -1)
            b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
            conv.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)

    def forward(self, xin, labels=None, imgs=None):
        xin = [xin[n] for n in self.feature_names]
        outputs = []
        origin_preds = []
        x_shifts = []
        y_shifts = []
        expanded_strides = []

        for k, (cls_conv, reg_conv, stride_this_level, x) in enumerate(
                zip(self.cls_convs, self.reg_convs, self.strides, xin)
        ):
            x = self.stems[k](x)
            cls_x = x
            reg_x = x

            cls_feat = cls_conv(cls_x)
            reg_feat = reg_conv(reg_x)

            reg_output = self.reg_preds[k](reg_feat)

            obj_output = self.obj_inits[k](reg_feat, reg_output)
            obj_output = self.obj_preds[k](obj_output)

            cls_output = self.cls_inits[k](cls_feat, reg_output)
            cls_output = self.cls_preds[k](cls_output)

            refine_output = self.refine_inits[k](reg_feat, reg_output)
            refine_output = self.refine_preds[k](refine_output)

            reg_output = refine_output

            if self.training and labels is not None:
                output = torch.cat([reg_output, obj_output, cls_output], 1)
                output, grid = self.get_output_and_grid(
                    output, k, stride_this_level
                )
                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])
                expanded_strides.append(
                    torch.full((1, grid.shape[1]),
                               stride_this_level,
                               dtype=xin[0].dtype,
                               device=xin[0].device)
                )
                if self.use_l1:
                    batch_size = reg_output.shape[0]
                    hsize, wsize = reg_output.shape[-2:]
                    reg_output = reg_output.view(
                        batch_size, self.n_anchors, 4, hsize, wsize
                    )
                    reg_output = reg_output.permute(0, 1, 3, 4, 2).reshape(
                        batch_size, -1, 4
                    )
                    origin_preds.append(reg_output.clone())

            else:
                output = torch.cat(
                    [reg_output, obj_output.sigmoid(), cls_output.sigmoid()], 1
                )

            outputs.append(output)

        if self.training and labels is not None:
            return self.get_losses(
                imgs,
                x_shifts,
                y_shifts,
                expanded_strides,
                labels,
                torch.cat(outputs, 1),
                origin_preds,
            )
        else:
            self.hw = [x.shape[-2:] for x in outputs]
            # [batch, n_anchors_all, 85]
            outputs = torch.cat(
                [x.flatten(start_dim=2) for x in outputs], dim=2
            ).permute(0, 2, 1)
            if self.decode_in_inference:
                return self.decode_outputs(outputs)
            else:
                return outputs

    def get_output_and_grid(self, output, k, stride):
        grid = self.grids[k]

        batch_size = output.shape[0]
        n_ch = 5 + self.num_classes
        hsize, wsize = output.shape[-2:]
        if grid.shape[2:4] != output.shape[2:4]:
            yv, xv = torch.meshgrid([torch.arange(hsize), torch.arange(wsize)], indexing='ij')
            grid = torch.stack((xv, yv), 2).view(1, 1, hsize, wsize, 2).type_as(output)
            self.grids[k] = grid

        output = output.view(batch_size, self.n_anchors, n_ch, hsize, wsize)
        output = output.permute(0, 1, 3, 4, 2).reshape(
            batch_size, self.n_anchors * hsize * wsize, -1
        )
        grid = grid.view(1, -1, 2)
        output[..., :2] = (output[..., :2] + grid) * stride
        output[..., 2:4] = torch.exp(output[..., 2:4]) * stride
        return output, grid

    def decode_outputs(self, outputs):
        grids = []
        strides = []
        for (hsize, wsize), stride in zip(self.hw, self.strides):
            yv, xv = torch.meshgrid([torch.arange(hsize), torch.arange(wsize)], indexing='ij')
            grid = torch.stack((xv, yv), 2).view(1, -1, 2).type_as(outputs)
            grids.append(grid)
            shape = grid.shape[:2]
            strides.append(torch.full((*shape, 1), stride, dtype=torch.long, device=outputs.device))

        grids = torch.cat(grids, dim=1)
        strides = torch.cat(strides, dim=1)

        outputs[..., :2] = (outputs[..., :2] + grids) * strides
        outputs[..., 2:4] = torch.exp(outputs[..., 2:4]) * strides
        return outputs

    def pts_2_bbox(self, pts, need_reshape=True):
        pts_shape = pts.shape
        if need_reshape:
            bbox = self.transform_method(pts.reshape(-1, pts.shape[-1]))
            return bbox.reshape(*pts_shape[:-1], -1)
        else:
            return self.transform_method(pts)

    def get_losses(
            self,
            imgs,
            x_shifts,
            y_shifts,
            expanded_strides,
            labels,
            outputs,
            origin_preds,
    ):
        bbox_preds = outputs[:, :, :4]  # [batch, n_anchors_all, 4]
        obj_preds = outputs[:, :, 4:5]  # [batch, n_anchors_all, 1]
        cls_preds = outputs[:, :, 5:]  # [batch, n_anchors_all, n_cls]

        # calculate targets
        nlabel = (labels.sum(dim=2) > 0).sum(dim=1)  # number of objects

        total_num_anchors = outputs.shape[1]
        x_shifts = torch.cat(x_shifts, 1)  # [1, n_anchors_all]
        y_shifts = torch.cat(y_shifts, 1)  # [1, n_anchors_all]
        expanded_strides = torch.cat(expanded_strides, 1)
        if self.use_l1:
            origin_preds = torch.cat(origin_preds, 1)

        cls_targets = []
        reg_targets = []
        l1_targets = []
        obj_targets = []
        fg_masks = []

        num_fg = 0.0
        num_gts = 0.0

        for batch_idx in range(outputs.shape[0]):
            num_gt = int(nlabel[batch_idx])
            num_gts += num_gt
            if num_gt == 0:
                cls_target = outputs.new_zeros((0, self.num_classes))
                reg_target = outputs.new_zeros((0, 4))
                l1_target = outputs.new_zeros((0, 4))
                obj_target = outputs.new_zeros((total_num_anchors, 1))
                fg_mask = outputs.new_zeros(total_num_anchors).bool()
            else:
                gt_bboxes_per_image = labels[batch_idx, :num_gt, 1:5]
                gt_classes = labels[batch_idx, :num_gt, 0]
                bboxes_preds_per_image = bbox_preds[batch_idx]

                (
                    gt_matched_classes,
                    fg_mask,
                    pred_ious_this_matching,
                    matched_gt_inds,
                    num_fg_img,
                ) = self.get_assignments(
                    batch_idx,
                    num_gt,
                    total_num_anchors,
                    gt_bboxes_per_image,
                    gt_classes,
                    bboxes_preds_per_image,
                    expanded_strides,
                    x_shifts,
                    y_shifts,
                    cls_preds,
                    bbox_preds,
                    obj_preds,
                    labels,
                    imgs,
                )

                num_fg += num_fg_img

                cls_target = F.one_hot(
                    gt_matched_classes.to(torch.int64), self.num_classes
                ) * pred_ious_this_matching.unsqueeze(-1)
                obj_target = fg_mask.unsqueeze(-1)
                reg_target = gt_bboxes_per_image[matched_gt_inds]
                if self.use_l1:
                    l1_target = self.get_l1_target(
                        outputs.new_zeros((num_fg_img, 4)),
                        gt_bboxes_per_image[matched_gt_inds],
                        expanded_strides[0][fg_mask],
                        x_shifts=x_shifts[0][fg_mask],
                        y_shifts=y_shifts[0][fg_mask],
                    )

            cls_targets.append(cls_target)
            reg_targets.append(reg_target)
            obj_targets.append(obj_target.float())
            fg_masks.append(fg_mask)
            if self.use_l1:
                l1_targets.append(l1_target)

        cls_targets = torch.cat(cls_targets, 0)
        reg_targets = torch.cat(reg_targets, 0)
        obj_targets = torch.cat(obj_targets, 0)
        fg_masks = torch.cat(fg_masks, 0)
        if self.use_l1:
            l1_targets = torch.cat(l1_targets, 0)

        obj_preds = obj_preds.view(-1, 1)

        mask = _dark_trik(obj_preds,  cls_preds.view(-1, self.num_classes), fg_masks, cls_targets)

        num_fg = max(num_fg, 1)
        loss_iou = (
                       self.iou_loss(bbox_preds.view(-1, 4)[fg_masks], reg_targets)
                   ).sum() / num_fg
        loss_obj = (
                           mask * self.bcewithlog_loss(obj_preds, obj_targets)
                   ).sum() / num_fg
        loss_cls = (
                       self.bcewithlog_loss(
                           cls_preds.view(-1, self.num_classes)[fg_masks], cls_targets
                       )
                   ).sum() / num_fg
        if self.use_l1:
            loss_l1 = (
                          self.l1_loss(origin_preds.view(-1, 4)[fg_masks], l1_targets)
                      ).sum() / num_fg
        else:
            loss_l1 = 0.0

        reg_weight = self.loss_iou_w

        loss = reg_weight * loss_iou + self.loss_obj_w * loss_obj + self.loss_cls_w * loss_cls + loss_l1

        return (
            loss,
            reg_weight * loss_iou,
            loss_obj,
            loss_cls,
            loss_l1,
            num_fg / max(num_gts, 1),
        )

    def get_l1_target(self, l1_target, gt, stride, x_shifts, y_shifts, eps=1e-8):
        l1_target[:, 0] = gt[:, 0] / stride - x_shifts
        l1_target[:, 1] = gt[:, 1] / stride - y_shifts
        l1_target[:, 2] = torch.log(gt[:, 2] / stride + eps)
        l1_target[:, 3] = torch.log(gt[:, 3] / stride + eps)
        return l1_target

    @torch.no_grad()
    def get_assignments(
            self,
            batch_idx,
            num_gt,
            total_num_anchors,
            gt_bboxes_per_image,
            gt_classes,
            bboxes_preds_per_image,
            expanded_strides,
            x_shifts,
            y_shifts,
            cls_preds,
            bbox_preds,
            obj_preds,
            labels,
            imgs,
    ):

        fg_mask, is_in_boxes_and_center = self.get_in_boxes_info(
            gt_bboxes_per_image,
            expanded_strides,
            x_shifts,
            y_shifts,
            total_num_anchors,
            num_gt,
        )

        bboxes_preds_per_image = bboxes_preds_per_image[fg_mask]
        cls_preds_ = cls_preds[batch_idx][fg_mask]
        obj_preds_ = obj_preds[batch_idx][fg_mask]
        num_in_boxes_anchor = bboxes_preds_per_image.shape[0]

        pair_wise_ious = bboxes_iou(gt_bboxes_per_image, bboxes_preds_per_image, False)

        gt_cls_per_image = (
            F.one_hot(gt_classes.to(torch.int64), self.num_classes)
            .float()
            .unsqueeze(1)
            .repeat(1, num_in_boxes_anchor, 1)
        )
        pair_wise_ious_loss = -torch.log(pair_wise_ious + 1e-8)

        cls_preds_ = (
                cls_preds_.float().sigmoid_().unsqueeze(0)
                * obj_preds_.float().sigmoid_().unsqueeze(0)
        )
        pair_wise_cls_loss = F.binary_cross_entropy(
            cls_preds_.sqrt_().repeat(num_gt, 1, 1), gt_cls_per_image, reduction="none"
        ).sum(-1)
        del cls_preds_

        cost = (
                pair_wise_cls_loss
                + 3.0 * pair_wise_ious_loss
                + 100000.0 * (~is_in_boxes_and_center)
        )

        (
            num_fg,
            gt_matched_classes,
            pred_ious_this_matching,
            matched_gt_inds,
        ) = self.dynamic_k_matching(cost, pair_wise_ious, gt_classes, num_gt, fg_mask)
        del pair_wise_cls_loss, cost, pair_wise_ious, pair_wise_ious_loss

        return (
            gt_matched_classes,
            fg_mask,
            pred_ious_this_matching,
            matched_gt_inds,
            num_fg,
        )

    def get_in_boxes_info(
            self,
            gt_bboxes_per_image,
            expanded_strides,
            x_shifts,
            y_shifts,
            total_num_anchors,
            num_gt,
    ):
        expanded_strides_per_image = expanded_strides[0]
        x_shifts_per_image = x_shifts[0] * expanded_strides_per_image
        y_shifts_per_image = y_shifts[0] * expanded_strides_per_image
        shifts_per_image = torch.stack([x_shifts_per_image, y_shifts_per_image], dim=-1)  # (A, 2)
        centers_per_image = shifts_per_image + 0.5 * expanded_strides_per_image.unsqueeze(1)  # (A, 2)
        gt_bboxes_per_image_lt = gt_bboxes_per_image[:, :2] - 0.5 * gt_bboxes_per_image[:, 2:]  # (G, 2)
        gt_bboxes_per_image_rb = gt_bboxes_per_image[:, :2] + 0.5 * gt_bboxes_per_image[:, 2:]  # (G, 2)

        # (1, A, 2) - (G, 1, 2)
        b_lt = centers_per_image.unsqueeze(0) - gt_bboxes_per_image_lt.unsqueeze(1)
        b_rb = gt_bboxes_per_image_rb.unsqueeze(1) - centers_per_image.unsqueeze(0)

        bbox_deltas = torch.cat([b_lt, b_rb], 2)

        is_in_boxes = bbox_deltas.min(dim=-1).values > 0.0
        is_in_boxes_all = is_in_boxes.sum(dim=0) > 0
        # in fixed center

        center_radius = 2.5

        # (G, A)
        expanded_strides_per_image_rp = center_radius * expanded_strides_per_image.unsqueeze(0).repeat(num_gt, 1)

        # (G, 1, 2) - (G, A, 1)
        gt_bboxes_per_image_lt = gt_bboxes_per_image[:, :2].unsqueeze(1) - expanded_strides_per_image_rp.unsqueeze(2)
        gt_bboxes_per_image_rb = gt_bboxes_per_image[:, :2].unsqueeze(1) + expanded_strides_per_image_rp.unsqueeze(2)

        # (1, A, 2) - (G, A, 2)
        c_lt = centers_per_image.unsqueeze(0) - gt_bboxes_per_image_lt
        c_rb = gt_bboxes_per_image_rb - centers_per_image.unsqueeze(0)
        center_deltas = torch.cat([c_lt, c_rb], 2)
        is_in_centers = center_deltas.min(dim=-1).values > 0.0
        is_in_centers_all = is_in_centers.sum(dim=0) > 0

        # in boxes and in centers
        is_in_boxes_anchor = is_in_boxes_all | is_in_centers_all

        is_in_boxes_and_center = (
                is_in_boxes[:, is_in_boxes_anchor] & is_in_centers[:, is_in_boxes_anchor]
        )
        return is_in_boxes_anchor, is_in_boxes_and_center

    def dynamic_k_matching(self, cost, pair_wise_ious, gt_classes, num_gt, fg_mask):
        # Dynamic K
        # ---------------------------------------------------------------
        matching_matrix = torch.zeros_like(cost, dtype=torch.uint8)

        ious_in_boxes_matrix = pair_wise_ious
        n_candidate_k = min(10, ious_in_boxes_matrix.size(1))
        topk_ious, _ = torch.topk(ious_in_boxes_matrix, n_candidate_k, dim=1)
        dynamic_ks = torch.clamp(topk_ious.sum(1).int(), min=1)
        dynamic_ks = dynamic_ks.detach().cpu().tolist()
        for gt_idx in range(num_gt):
            _, pos_idx = torch.topk(
                cost[gt_idx], k=dynamic_ks[gt_idx], largest=False
            )
            matching_matrix[gt_idx][pos_idx] = 1

        del topk_ious, dynamic_ks, pos_idx

        anchor_matching_gt = matching_matrix.sum(0)
        if (anchor_matching_gt > 1).sum() > 0:
            _, cost_argmin = torch.min(cost[:, anchor_matching_gt > 1], dim=0)
            matching_matrix[:, anchor_matching_gt > 1] *= 0
            matching_matrix[cost_argmin, anchor_matching_gt > 1] = 1
        fg_mask_inboxes = matching_matrix.sum(0) > 0
        num_fg = fg_mask_inboxes.sum().item()

        fg_mask[fg_mask.clone()] = fg_mask_inboxes

        matched_gt_inds = matching_matrix[:, fg_mask_inboxes].argmax(0)
        gt_matched_classes = gt_classes[matched_gt_inds]

        pred_ious_this_matching = (matching_matrix * pair_wise_ious).sum(0)[
            fg_mask_inboxes
        ]
        return num_fg, gt_matched_classes, pred_ious_this_matching, matched_gt_inds

    def postprocess_detections(self, pred, image_shapes):
        return PointsXHead.post_process(pred, image_shapes,
                                        self.box_score_thresh,
                                        self.box_nms_thresh,
                                        self.box_detections_per_img
                                        )

    @classmethod
    def post_process(cls, pred, image_shapes, box_score_thresh, box_nms_thresh, box_detections_per_img):
        from torchvision.ops import boxes as box_ops

        all_boxes = []
        all_scores = []
        all_labels = []

        for pred_i, image_shape in zip(pred, image_shapes):
            boxes = xywh2xyxy(pred_i[:, :4])
            boxes = box_ops.clip_boxes_to_image(boxes, image_shape)
            scores = pred_i[:, 5:] * pred_i[:, 4:5]
            scores, labels = scores.max(1)

            # batch everything, by making every class prediction be a separate instance
            boxes = boxes.reshape(-1, 4)
            scores = scores.reshape(-1)
            labels = labels.reshape(-1)

            # remove low scoring boxes
            inds = torch.nonzero(scores > box_score_thresh, as_tuple=False).squeeze(1)
            boxes, scores, labels = boxes[inds], scores[inds], labels[inds]

            # remove empty boxes
            keep = box_ops.remove_small_boxes(boxes, min_size=4)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

            # non-maximum suppression, independently done per class
            keep = box_ops.batched_nms(boxes, scores, labels, box_nms_thresh)
            # keep only topk scoring predictions
            keep = keep[:box_detections_per_img]
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]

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
