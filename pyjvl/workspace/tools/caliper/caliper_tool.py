'''
Copyright (C) 2023 JABIL

'''
import numpy as np
from pyjvl.workspace.framework import ToolBase


__all__ = ['CaliperTool']


class CaliperTool(ToolBase):
    class Result:
        class Edge:
            def __init__(self):
                self.x = 0.0
                self.y = 0.0
                self.amplitude = 0.0
                self.used = True

        def __init__(self):
            MAX_COUNT = 7
            self.count = 0
            self._edges = [CaliperTool.Result.Edge() for _ in range(MAX_COUNT)]

        @property
        def edges(self):
            return self._edges

        @edges.setter
        def edges(self, new):
            self.count = min(len(new), len(self._edges))
            for i in range(self.count):
                self._edges[i].x = new[i].x
                self._edges[i].y = new[i].y
                self._edges[i].amplitude = new[i].amplitude
                self._edges[i].used = new[i].used


    def __init__(self, name):
        super().__init__(name)
        from pyjvl._C.libjvl import FindPoint, ReferenceSystem, RotRect
        self.op = FindPoint()
        self.input_image = np.empty(0)
        self.edge_param = FindPoint.EdgeParam()
        self.align = ReferenceSystem()
        self.region = RotRect()
        self.result = CaliperTool.Result()
        self.add_inputs("input_image")
        self.add_outputs("result.count",
                         "result.edges[0].x",
                         "result.edges[0].y")

    def run(self):
        self.op.set_align(self.align)
        self.op.set_edge_param(self.edge_param)
        self.op.set_shape_param(self.region)
        result = self.op.run(self.input_image)
        self.result.edges = result.edges
        self.fresh_outputs_linked_pins()
