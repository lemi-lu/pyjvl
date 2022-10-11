'''
Copyright (C) 2022 JABIL

'''
import torch
import torch.nn.functional as F
from torch import nn
import numpy as np

from ..base.losses import RotatedIoULoss, KFIOULoss

__all__ = ["RotateYOLOXHead"]

from pyjvl.obj_detection.core.blocks import BaseConv, DWConv
from pyjvl.obj_detection_oriented.base.rot_det_head import RotateDetectionHead
from pyjvl.obj_detection_oriented.base.angle_transform import norm_angle
from ..base.utils import points_in_rot_boxes


def cosine_distance(boxes_a, boxes_b):
    """
    Args:
        boxes_a (torch.FloatTensor): shape of (N, 5), boxes in format of (x, y, w, h, a)
        boxes_b (torch.FloatTensor): shape of (M, 5), boxes in format of (x, y, w, h, a)
    """
    # (N, 1) - (1, M) -> (N, M)
    diff = boxes_a[:, None, -1] - boxes_b[None, :, -1]
    return torch.abs(torch.cos(diff * 0.5))


class RotateYOLOXHead(RotateDetectionHead):

    def __init__(
            self,
            in_channels,
            num_classes,
            feature_names,
            featmap_strides,
            width=1.0,
            act="lrelu",
            conv_stacks=2,
            depthwise=False,
            box_score_thresh=0.05,
            box_nms_thresh=0.5,
            box_detections_per_img=100,
            loss_iou_w=5.0,
            loss_obj_w=1.0,
            loss_cls_w=1.0,
            use_l1=True
    ):
        """
        Args:
            act (str): activation type of conv. Defalut value: "silu".
            depthwise (bool): whether apply depthwise conv in conv branch. Defalut value: False.
        """
        super().__init__(box_score_thresh, box_nms_thresh, box_detections_per_img)

        self.n_anchors = 1
        self.in_channels = in_channels
        self.depthwise = depthwise
        self.width = width
        self.act = act
        self.num_classes = num_classes
        self.feature_names = feature_names
        self.strides = featmap_strides
        self.conv_stacks = conv_stacks
        self.use_l1 = use_l1

        self.loss_iou_w = loss_iou_w
        self.loss_obj_w = loss_obj_w
        self.loss_cls_w = loss_cls_w

        self.bcewithlog_loss = nn.BCEWithLogitsLoss(reduction="none")
        self.iou_loss = RotatedIoULoss(reduction="none")
        self.grids = [torch.zeros(1)] * len(in_channels)

        self.register_buffer("gap", torch.tensor([0., np.pi / 2., -np.pi / 2., np.pi]))

        self.init_modules()

    def init_modules(self):
        in_channels = self.in_channels
        depthwise = self.depthwise
        width = self.width
        act = self.act
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.ang_convs = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.ang_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.stems = nn.ModuleList()
        Conv = DWConv if depthwise else BaseConv

        for i in range(len(in_channels)):
            self.stems.append(
                BaseConv(
                    in_channels=int(in_channels[i] * width),
                    out_channels=int(256 * width),
                    ksize=1,
                    stride=1,
                    act=act,
                )
            )
            self.cls_convs.append(
                nn.Sequential(
                    *[
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            ksize=3,
                            stride=1,
                            act=act,
                        ) for _ in range(self.conv_stacks)
                    ]
                )
            )
            self.reg_convs.append(
                nn.Sequential(
                    *[
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            ksize=3,
                            stride=1,
                            act=act,
                        ) for _ in range(self.conv_stacks)
                    ]
                )
            )
            self.ang_convs.append(
                nn.Sequential(
                    *[
                        Conv(
                            in_channels=int(256 * width),
                            out_channels=int(256 * width),
                            ksize=3,
                            stride=1,
                            act=act,
                        ) for _ in range(self.conv_stacks)
                    ]
                )
            )
            self.cls_preds.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=int(256 * width),
                        out_channels=self.n_anchors * self.num_classes,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                    )
                )

            )
            self.reg_preds.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=int(256 * width),
                        out_channels=5,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                    )
                )
            )
            self.ang_preds.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=int(256 * width) + 1,
                        out_channels=4,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                    )
                )
            )
            self.obj_preds.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=int(256 * width),
                        out_channels=self.n_anchors * 1,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                    )
                )
            )

    def forward(self, xin):
        xin = [xin[n] for n in self.feature_names]
        outputs = []

        for k, (cls_conv, reg_conv, ang_conv, stride_this_level, x) in enumerate(
                zip(self.cls_convs, self.reg_convs, self.ang_convs, self.strides, xin)
        ):
            x = self.stems[k](x)
            cls_x = x
            reg_x = x
            ang_x = x

            cls_feat = cls_conv(cls_x)
            cls_output = self.cls_preds[k](cls_feat)

            reg_feat = reg_conv(reg_x)
            reg_output = self.reg_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)

            ang_feat = ang_conv(ang_x)
            ang_output = self.ang_preds[k](torch.cat([ang_feat, reg_output[:, -1:].detach()], dim=1))

            output = torch.cat(
                [ang_output, reg_output, obj_output, cls_output], 1
            )

            outputs.append(output)

        return outputs
    def loss(self, outputs, labels):
        x_shifts = []
        y_shifts = []
        expanded_strides = []

        cat_outputs = []
        origin_reg_preds = []
        for k, (output, stride_this_level) in enumerate(zip(outputs, self.strides)):
            bsz, _, hs, ws = output.shape
            reg_output = output[:, :self.n_anchors * 5]
            reg_output = reg_output.view(bsz, self.n_anchors, 5, hs, ws)
            reg_output = reg_output.permute(0, 1, 3, 4, 2).reshape(bsz, -1, 5)
            origin_reg_preds.append(reg_output)

            output, grid = self.get_output_and_grid(
                output, k, stride_this_level
            )
            cat_outputs.append(output)
            x_shifts.append(grid[:, :, 0])
            y_shifts.append(grid[:, :, 1])
            expanded_strides.append(
                torch.full((1, grid.shape[1]),
                           stride_this_level,
                           dtype=output.dtype,
                           device=output.device)
            )

        cat_outputs = torch.cat(cat_outputs, 1)
        (
            loss,
            loss_iou,
            loss_obj,
            loss_cls,
            loss_l1,
            num_fg,
        ) = self.get_losses(x_shifts, y_shifts, expanded_strides, labels, cat_outputs, origin_reg_preds)
        return {"loss_iou": loss_iou,
                "loss_obj": loss_obj,
                "loss_cls": loss_cls,
                "loss_l1": loss_l1}

    def get_output_and_grid(self, output, k, stride):
        grid = self.grids[k]

        batch_size = output.shape[0]
        n_ch = 10 + self.num_classes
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
        output[..., 0:4] = F.gumbel_softmax(output[..., 0:4], hard=True, dim=-1) * self.gap[None, None]
        output[..., 4:6] = (output[..., 4:6] + grid) * stride
        output[..., 6:8] = torch.exp(output[..., 6:8]) * stride
        #         output[..., 8:9] = norm_angle(output[..., 8:9])
        return output, grid

    def decode_outputs(self, outputs):

        self.hw = [x.shape[-2:] for x in outputs]
        # [batch, n_anchors_all, 6 + n_classes]
        outputs = torch.cat(
            [x.flatten(start_dim=2) for x in outputs], dim=2
        ).permute(0, 2, 1)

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
        outputs[..., 0:4] = F.gumbel_softmax(outputs[..., 0:4], hard=True, dim=-1) * self.gap[None, None]
        outputs[..., 4:6] = (outputs[..., 4:6] + grids) * strides
        outputs[..., 6:8] = torch.exp(outputs[..., 6:8]) * strides
        #         outputs[..., 8:9] = norm_angle(outputs[..., 8:9] )
        outputs[..., 9:].sigmoid_()

        b, n, c = outputs.shape
        outputs = outputs.reshape(-1, c)
        phases = torch.abs(outputs[..., 0:4].sum(dim=-1)).reshape(-1)
        mask = (torch.abs(phases) > np.pi / 3.) & (torch.abs(phases) < np.pi)
        # mask = phases == np.pi / 2.
        outputs[mask, 6:8] = torch.cat([outputs[mask, 7:8], outputs[mask, 6:7]], dim=-1)
        outputs[..., 8:9] = outputs[..., 8:9] + outputs[..., 0:4].sum(dim=-1, keepdim=True)
        outputs = outputs.reshape(b, n, c)

        return outputs[..., 4:]

    def get_losses(
            self,
            x_shifts,
            y_shifts,
            expanded_strides,
            labels,
            outputs,
            origin_reg_preds,
    ):
        ang_preds = outputs[:, :, :4]
        bbox_preds = outputs[:, :, 4:9]  # [batch, n_anchors_all, 5]
        obj_preds = outputs[:, :, 9:10]  # [batch, n_anchors_all, 1]
        cls_preds = outputs[:, :, 10:]  # [batch, n_anchors_all, n_cls]

        # calculate targets
        nlabel = (labels.sum(dim=2) > 0).sum(dim=1)  # number of objects

        total_num_anchors = outputs.shape[1]
        x_shifts = torch.cat(x_shifts, 1)  # [1, n_anchors_all]
        y_shifts = torch.cat(y_shifts, 1)  # [1, n_anchors_all]
        expanded_strides = torch.cat(expanded_strides, 1)

        strides = []
        cls_targets = []
        reg_targets = []
        obj_targets = []
        fg_masks = []

        num_fg = 0.0
        num_gts = 0.0

        for batch_idx in range(outputs.shape[0]):
            num_gt = int(nlabel[batch_idx])
            num_gts += num_gt
            if num_gt == 0:
                cls_target = outputs.new_zeros((0, self.num_classes))
                reg_target = outputs.new_zeros((0, 5))
                obj_target = outputs.new_zeros((total_num_anchors, 1))
                fg_mask = outputs.new_zeros(total_num_anchors).bool()
            else:
                gt_box_per_image = labels[batch_idx, :num_gt, 1:6]
                gt_classes = labels[batch_idx, :num_gt, 0]
                box_preds_per_image = bbox_preds[batch_idx]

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
                    gt_box_per_image,
                    gt_classes,
                    box_preds_per_image,
                    expanded_strides,
                    x_shifts,
                    y_shifts,
                    cls_preds,
                    bbox_preds,
                    obj_preds,
                    labels,
                )

                num_fg += num_fg_img

                cls_target = F.one_hot(
                    gt_matched_classes.to(torch.int64), self.num_classes
                ) * pred_ious_this_matching.unsqueeze(-1)
                obj_target = fg_mask.unsqueeze(-1)
                reg_target = gt_box_per_image[matched_gt_inds]

            strides.append(expanded_strides[0][fg_mask])
            cls_targets.append(cls_target)
            reg_targets.append(reg_target)
            obj_targets.append(obj_target.float())
            fg_masks.append(fg_mask)

        strides = torch.cat(strides, 0)
        cls_targets = torch.cat(cls_targets, 0)
        reg_targets = torch.cat(reg_targets, 0)
        obj_targets = torch.cat(obj_targets, 0)
        fg_masks = torch.cat(fg_masks, 0)

        obj_preds = obj_preds.reshape(-1, 1)

        bbox_preds = bbox_preds.reshape(-1, 5)[fg_masks]
        ang_preds = ang_preds.reshape(-1, 4)[fg_masks]

        num_fg = max(num_fg, 1)
        if isinstance(self.iou_loss, KFIOULoss):
            loss_iou = (
                           self.iou_loss(bbox_preds, reg_targets, strides)
                       ).sum() / num_fg
        else:
            loss_iou = (
                           self.iou_loss(bbox_preds, reg_targets)
                       ).sum() / num_fg

        loss_obj = (
                       self.bcewithlog_loss(obj_preds, obj_targets)
                   ).sum() / num_fg
        loss_cls = (
                       self.bcewithlog_loss(
                           cls_preds.reshape(-1, self.num_classes)[fg_masks], cls_targets
                       )
                   ).sum() / num_fg
        loss_angle = torch.abs(ang_preds.sum(dim=-1) + bbox_preds[:, 4].detach() - reg_targets[:, 4])

        if self.use_l1:
            loss_l1 = loss_angle.sum() / num_fg
        else:
            loss_l1 = loss_angle.sum() / num_fg

        reg_weight = self.loss_iou_w

        loss = reg_weight * loss_iou + self.loss_obj_w * loss_obj + self.loss_cls_w * loss_cls + reg_weight * loss_l1

        return (
            loss,
            reg_weight * loss_iou,
            loss_obj,
            loss_cls,
            reg_weight * loss_l1,
            num_fg / max(num_gts, 1),
        )

    @torch.no_grad()
    def get_assignments(
            self,
            batch_idx,
            num_gt,
            total_num_anchors,
            gt_box_per_image,
            gt_classes,
            box_preds_per_image,
            expanded_strides,
            x_shifts,
            y_shifts,
            cls_preds,
            bbox_preds,
            obj_preds,
            labels,
    ):
        from mmcv.ops import box_iou_rotated

        fg_mask, is_in_boxes_and_center = self.get_in_boxes_info(
            gt_box_per_image,
            expanded_strides,
            x_shifts,
            y_shifts,
            total_num_anchors,
            num_gt,
        )

        box_preds_per_image = box_preds_per_image[fg_mask]
        cls_preds_ = cls_preds[batch_idx][fg_mask]
        obj_preds_ = obj_preds[batch_idx][fg_mask]
        num_in_boxes_anchor = box_preds_per_image.shape[0]

        # n_gt = len(gt_box_per_image)
        # n_pr = len(box_preds_per_image)
        # gt_box_per_image_repeat = gt_box_per_image.repeat(1, n_pr).reshape(n_gt * n_pr, -1)
        # box_preds_per_image_repeat = box_preds_per_image.repeat(n_gt, 1)
        #
        # pair_wise_ious = diff_iou_rotated_2d(gt_box_per_image_repeat[None],
        #                                      box_preds_per_image_repeat[None]).reshape(n_gt, n_pr)
        #
        # del gt_box_per_image_repeat, box_preds_per_image_repeat

        pair_wise_angs = cosine_distance(gt_box_per_image, box_preds_per_image)
        pair_wise_ious = box_iou_rotated(gt_box_per_image,
                                         box_preds_per_image)

        pair_wise_cost = torch.clamp((pair_wise_angs * pair_wise_ious + 0.5), 0, 1)

        gt_cls_per_image = (
            F.one_hot(gt_classes.to(torch.int64), self.num_classes)
            .float()
            .unsqueeze(1)
            .repeat(1, num_in_boxes_anchor, 1)
        )
        pair_wise_cost_loss = -torch.log(pair_wise_cost + 1e-8)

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
                + 3.0 * pair_wise_cost_loss
                + 100000.0 * (~is_in_boxes_and_center)
        )

        (
            num_fg,
            gt_matched_classes,
            pred_ious_this_matching,
            matched_gt_inds,
        ) = self.dynamic_k_matching(cost, pair_wise_cost, gt_classes, num_gt, fg_mask)
        del pair_wise_cls_loss, cost, pair_wise_cost, pair_wise_cost_loss

        return (
            gt_matched_classes,
            fg_mask,
            pred_ious_this_matching,
            matched_gt_inds,
            num_fg,
        )

    def get_in_boxes_info(
            self,
            gt_box_per_image,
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

        is_in_boxes = points_in_rot_boxes(centers_per_image,
                                          gt_box_per_image).permute(1, 0).bool()  # (G, A)
        is_in_boxes_all = is_in_boxes.sum(dim=0) > 0  # (A, )
        # in fixed center

        center_radius = 2.5

        # (G, A)
        expanded_strides_per_image_rp = center_radius * expanded_strides_per_image.unsqueeze(0).repeat(num_gt, 1)

        # (G, 1, 2) - (G, A, 1)
        gt_box_per_image_lt = gt_box_per_image[:, :2].unsqueeze(1) - expanded_strides_per_image_rp.unsqueeze(2)
        gt_box_per_image_rb = gt_box_per_image[:, :2].unsqueeze(1) + expanded_strides_per_image_rp.unsqueeze(2)

        # (1, A, 2) - (G, A, 2)
        c_lt = centers_per_image.unsqueeze(0) - gt_box_per_image_lt
        c_rb = gt_box_per_image_rb - centers_per_image.unsqueeze(0)
        center_deltas = torch.cat([c_lt, c_rb], 2)
        is_in_centers = center_deltas.min(dim=-1).values > 0.0
        is_in_centers_all = is_in_centers.sum(dim=0) > 0

        is_in_boxes_anchor = is_in_boxes_all | is_in_centers_all

        # in boxes and in centers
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
