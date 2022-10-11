'''
Copyright (C) 2022 JABIL

'''
import torch
from torch import nn
from torchvision.ops import DeformConv2d

__all__ = ["RotatePointsXHead"]

from pyjvl.obj_detection.core.blocks import BaseConv, DWConv
from pyjvl.obj_detection_oriented.rotate_yolox.rot_yolox_head import RotateYOLOXHead


class RotatePointsXHead(RotateYOLOXHead):

    def __init__(self, in_channels,
                 num_classes,
                 feature_names,
                 featmap_strides,
                 feature_channels=256,
                 width=1.0,
                 act="lrelu",
                 conv_stacks=2,
                 num_points=9,
                 depthwise=False,
                 box_score_thresh=0.05,
                 box_nms_thresh=0.5,
                 box_detections_per_img=100,
                 loss_iou_w=5.0, loss_obj_w=1.0, loss_cls_w=1.0, use_l1=True):

        self.feature_channels = feature_channels
        self.num_points = num_points
        super().__init__(in_channels, num_classes, feature_names, featmap_strides, width, act, conv_stacks, depthwise,
                         box_score_thresh, box_nms_thresh, box_detections_per_img, loss_iou_w, loss_obj_w, loss_cls_w,
                         use_l1)

    def init_modules(self):
        depthwise = self.depthwise
        width = self.width
        in_channels = self.in_channels
        act = self.act
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.reg_cvts = nn.ModuleList()
        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.obj_preds = nn.ModuleList()
        self.ang_preds = nn.ModuleList()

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
            self.reg_cvts.append(
                nn.Sequential(
                    Conv(
                        in_channels=self.num_points * 2,
                        out_channels=self.num_points * 2,
                        ksize=3,
                        stride=1,
                        act=act,
                    ),
                    nn.Conv2d(self.num_points * 2,
                              5,
                              kernel_size=3, padding=1,
                              )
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
                             kernel_size=3, padding=1, )
            )
            self.refine_preds.append(
                nn.Conv2d(
                    in_channels=int(self.feature_channels * width),
                    out_channels=5,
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
            self.ang_preds.append(
                nn.Conv2d(
                    in_channels=int(self.feature_channels * width)  + 1,
                    out_channels=4,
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

    def forward(self, xin):
        xin = [xin[n] for n in self.feature_names]
        outputs = []

        for k, (cls_conv, reg_conv, stride_this_level, x) in enumerate(
                zip(self.cls_convs, self.reg_convs, self.strides, xin)
        ):
            x = self.stems[k](x)
            cls_x = x
            reg_x = x

            cls_feat = cls_conv(cls_x)
            reg_feat = reg_conv(reg_x)

            reg_output = self.reg_preds[k](reg_feat)
            reg_target = self.reg_cvts[k](reg_output)

            obj_output = self.obj_inits[k](reg_feat, reg_output)
            obj_output = self.obj_preds[k](obj_output)

            cls_output = self.cls_inits[k](cls_feat, reg_output)
            cls_output = self.cls_preds[k](cls_output)

            refine_output = self.refine_inits[k](reg_feat, reg_output)
            refine_output = self.refine_preds[k](refine_output)

            reg_output = refine_output + reg_target
            ang_output = self.ang_preds[k](torch.cat([reg_feat, reg_output[:, -1:].detach()], dim=1))

            output = torch.cat(
                [ang_output, reg_output, obj_output, cls_output], 1
            )

            outputs.append(output)

        return outputs
