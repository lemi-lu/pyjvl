'''
Copyright (C) 2023 JABIL

'''
import numpy as np
from pyjvl.workspace.framework import ToolBase
from .caliper_tool import CaliperTool


__all__ = ['FindLineTool']


class FindLineTool(ToolBase):
    class Result(CaliperTool.Result):
        def __init__(self):
            super().__init__()
            from pyjvl._C.libjvl import Line
            self.find = False
            self.score = 0.0
            self.line = Line()

    def __init__(self, name):
        super().__init__(name)
        from pyjvl._C.libjvl import FindLine, ReferenceSystem, FitParam
        self.op = FindLine()
        self.input_image = np.empty(0)
        self.align = ReferenceSystem()
        self.edge_param = FindLine.EdgeParam()
        self.shape_param = FindLine.ShapeParam()
        self.fit_param = FitParam()
        self.result = FindLineTool.Result()
        self.add_inputs("input_image")
        self.add_outputs("result.line")

    def run(self):
        self.op.set_align(self.align)
        self.op.set_edge_param(self.edge_param)
        self.op.set_shape_param(self.shape_param)
        self.op.set_fit_param(self.fit_param)
        result = self.op.run(self.input_image)
        self.result.edges = result.edges
        self.result.find = result.find
        self.result.score = result.score
        self.result.line = result.line
        self.fresh_outputs_linked_pins()
