"""
Copyright (C) 2023 JABIL

"""
import numpy as np
from pyjvl.workspace.framework import ToolBase, ToolPin
from pyjvl.cv.patinspect import PatInspect

__all__ = ['PatInspectTool']


class PatInspectTool(ToolBase):
    """
    PatInspectTool

        t = PatInspectTool('xxx')
        t.add_input('input_image', Image)
        t.add_output('image_diff', Image)

    """

    def __init__(self, name):
        super().__init__(name)
        self.op = PatInspect()
        self.param = self.op.PatInspectParam()
        self.input_image = np.empty(0)
        self.diff_image = np.empty(0)
        self.pat_img = np.empty(0)
        self.threshold_pat_img = np.empty(0)
        self.add_inputs("input_image")
        self.add_outputs("diff_image")

    def train_add_img(self, add_img):
        self.op.set_param(self.param)
        # 统计训练当前模式
        self.op.train_image_list.append(add_img)
        pat_img, threshold_pat_img = self.op.train()
        self.pat_img = pat_img
        self.threshold_pat_img = threshold_pat_img

    def run(self):
        self.op.set_param(self.param)
        diff_image = self.op.run(self.input_image, self.pat_img, self.threshold_pat_img)
        self.diff_image = diff_image
        return diff_image
