"""
Copyright (C) 2023 JABIL

"""
import numpy as np
from pyjvl.workspace.framework import ToolBase, ToolPin
from pyjvl.cv.beadinspect import BeadInspect

__all__ = ['BeadInspectTool']


class BeadInspectTool(ToolBase):
    """
    BeadInspectTool

        t = BeadInspectTool('xxx')
        t.add_input('input_image', Image)

    """

    class Result:
        def __init__(self):
            self.count = 0
            self.defects_index = []
            self._defects = []

        @property
        def defects(self):
            return self._defects

        @defects.setter
        def defects(self, defects_info):
            self.count = len(defects_info)
            self.defects_index = [defects_info[i]["index"] for i in range(self.count)]
            self._defects = defects_info

    def __init__(self, name):
        super().__init__(name)
        self.op = BeadInspect()
        self.param = self.op.BeadInspectParam()
        self.input_image = np.empty(0)
        self.result = BeadInspectTool.Result()
        self.add_inputs("input_image")
        self.add_outputs("result.count",
                         "result.defects",
                         "result.defects_index")
        self.train_res = None

    def train(self):
        self.op.set_param(self.param)
        _, _, train_res = self.op.train(self.param.train_img)
        self.train_res = train_res

    def run(self):
        self.op.set_param(self.param)
        result = self.op.run(self.input_image, self.train_res)
        self.result.defects = result
        self.fresh_outputs_linked_pins()
