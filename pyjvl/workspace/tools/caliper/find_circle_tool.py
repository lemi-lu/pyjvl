'''
Copyright (C) 2023 JABIL

'''
import numpy as np
from pyjvl.workspace.framework import ToolBase
from .caliper_tool import CaliperTool


__all__ = ['FindCircleTool']


class FindCircleTool(ToolBase):
    class Result(CaliperTool.Result):
        def __init__(self):
            super().__init__()
            from pyjvl._C.libjvl import Circle
            self.find = False
            self.score = 0.0
            self.circle = Circle()

    def __init__(self, name):
        super().__init__(name)
        from pyjvl._C.libjvl import FindCircle, ReferenceSystem, FitParam
        self.op = FindCircle()
        self.input_image = np.empty(0)
        self.align = ReferenceSystem()
        self.edge_param = FindCircle.EdgeParam()
        self.shape_param = FindCircle.ShapeParam()
        self.fit_param = FitParam()
        self.result = FindCircleTool.Result()
        self.add_inputs("input_image")
        self.add_outputs("result.circle")

    def run(self):
        self.op.set_align(self.align)
        self.op.set_edge_param(self.edge_param)
        self.op.set_shape_param(self.shape_param)
        self.op.set_fit_param(self.fit_param)
        result = self.op.run(self.input_image)
        self.result.edges = result.edges
        self.result.find = result.find
        self.result.score = result.score
        self.result.circle = result.circle
        self.fresh_outputs_linked_pins()
