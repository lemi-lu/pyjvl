'''
Copyright (C) 2022 JABIL

'''

import json

__all__ = ['PyPointParam', 'PyLineParam', 'PyCircleParam', 'PyPointResult', 'PyLineResult', 'PyCircleResult',
           'PyCaliperParam', 'PyCounterParam', 'PyCounterResult']


class PyEdgeParam:
    def __init__(self, tool):
        self._tool = tool
        self._init = True
        self.sigma = 1
        self.threshold = 30
        self.transition = 'positive'
        self.select = 'all'
        self.interpolation = 'nearest neighbor'
        self._init = False

    def _get_json(self):
        return {'sigma': self.sigma, 'threshold': self.threshold, 'select': self.select,
                'transition': self.transition, 'interpolation': self.interpolation}

    def _load_json(self, json):
        self._init = True
        for attr in json.keys():
            setattr(self, attr, json[attr])
        self._init = False

    def __repr__(self):
        return f'sigma:{self.sigma:.2f}, threshold:{int(self.threshold)}, select:{self.select}, transition:{self.transition}, interpolation:{self.interpolation}'

    def __setattr__(self, key, value):
        self.__dict__[key] = value
        if key not in ['_tool', '_init'] and not self._init and self._tool._set:
            self._tool._update_edge(event={'name': 'set', 'key': key, 'value': value})


class PyFitParam:
    def __init__(self, tool):
        self._tool = tool
        self._init = True
        self.min_score = 0.7
        self.distance_threshold = 3.5
        self.max_num_iterations = -1
        self._init = False

    def _get_json(self):
        return {'min_score': self.min_score, 'distance_threshold': self.distance_threshold,
                'max_num_iterations': self.max_num_iterations}

    def _load_json(self, json):
        self._init = True
        for attr in json.keys():
            setattr(self, attr, json[attr])
        self._init = False

    def __repr__(self):
        return f'min score:{self.min_score:.2f}, distance_threshold:{self.distance_threshold:.1f}, max_num_iterations:{int(self.max_num_iterations)}'

    def __setattr__(self, key, value):
        self.__dict__[key] = value
        if key not in ['_tool', '_init'] and not self._init and self._tool._set:
            self._tool._update_fit(event={'name': 'set', 'key': key, 'value': value})


class PyPointShapeParam:
    def __init__(self, tool):
        self._tool = tool
        self._init = True
        self.length1 = 15
        self.length2 = 5
        self.x = 0
        self.y = 0
        self.angle = 0
        self._init = False

    def _get_json(self):
        return {'length1': self.length1, 'length2': self.length2, 'x': self.x, 'y': self.y, 'angle': self.angle}

    def _load_json(self, json):
        self._init = True
        for attr in json.keys():
            setattr(self, attr, json[attr])
        self._init = False

    def __repr__(self):
        if self.x is None:
            return f'length1:{self.length1:.1f}, length2:{self.length2:.1f}'
        else:
            return f'length1:{self.length1:.1f}, length2:{self.length2:.1f}, point:({self.x:.2f}, {self.y:.2f}), angle:{self.angle}'

    def __setattr__(self, key, value):
        self.__dict__[key] = value
        if key not in ['_tool', '_init'] and not self._init and self._tool._set:
            self._tool._update_shape(event={'name': 'set', 'key': key, 'value': value})


class PyLineShapeParam:
    def __init__(self, tool):
        self._tool = tool
        self._init = True
        self.length1 = 15
        self.length2 = 5
        self.num_measure = 6
        self.x_begin = 0
        self.x_end = 0
        self.y_begin = 0
        self.y_end = 0
        self._init = False

    def _get_json(self):
        return {'length1': self.length1, 'length2': self.length2, 'num_measure': self.num_measure,
                'x_begin': self.x_begin,
                'y_begin': self.y_begin, 'x_end': self.x_end, 'y_end': self.y_end}

    def _load_json(self, json):
        self._init = True
        for attr in json.keys():
            setattr(self, attr, json[attr])
        self._init = False

    def __repr__(self):
        if self.x_begin is None:
            return f'length1:{self.length1:.1f}, length2:{self.length2:.1f}, num_measure:{int(self.num_measure)}'
        else:
            return f'length1:{self.length1:.1f}, length2:{self.length2:.1f}, num_measure:{int(self.num_measure)}, start:({self.x_begin:.2f}, {self.y_begin:.2f}), end:({self.x_end:.2f}, {self.y_end:.2f})'

    def __setattr__(self, key, value):
        self.__dict__[key] = value
        if key not in ['_tool', '_init'] and not self._init and self._tool._set:
            self._tool._update_shape(event={'name': 'set', 'key': key, 'value': value})


class PyCircleShapeParam:
    def __init__(self, tool):
        self._tool = tool
        self._init = True
        self.length1 = 15
        self.length2 = 5
        self.num_measure = 6
        self.x = 0
        self.y = 0
        self.radius = 0
        self.start_t = 0
        self.end_t = 0
        self._init = False

    def _get_json(self):
        return {'length1': self.length1, 'length2': self.length2, 'num_measure': self.num_measure, 'x': self.x,
                'y': self.y,
                'radius': self.radius, 'start_t': self.start_t, 'end_t': self.end_t}

    def _load_json(self, json):
        self._init = True
        for attr in json.keys():
            setattr(self, attr, json[attr])
        self._init = False

    def __repr__(self):
        if self.x is None:
            return f'length1:{self.length1:.1f}, length2:{self.length2:.1f}, num_measure:{int(self.num_measure)}'
        else:
            return f'length1:{self.length1:.1f}, length2:{self.length2:.1f}, num_measure:{int(self.num_measure)}, x:{self.x:.1f}, y:{self.y:.1f}, radius:{self.radius:.2f}, start_phi:{self.start_t:.2f}, end_phi:{self.end_t:.2f}'

    def __setattr__(self, key, value):
        self.__dict__[key] = value
        if key not in ['_tool', '_init'] and not self._init and self._tool._set:
            self._tool._update_shape(event={'name': 'set', 'key': key, 'value': value})


class PyCounterShapeParam:
    def __init__(self, tool):
        self._tool = tool
        self._init = True
        self.length1 = 15
        self.length2 = 5
        self.num_measure = 6
        self.template_line1_angle = 0
        self.template_line2_angle = 0
        self.template_x = 0
        self.template_y = 0
        self.line1_x_begin = 0
        self.line1_x_end = 0
        self.line1_y_begin = 0
        self.line1_y_end = 0
        self.line2_x_begin = 0
        self.line2_x_end = 0
        self.line2_y_begin = 0
        self.line2_y_end = 0
        self._init = False

    def _get_json(self):
        return {'length1': self.length1, 'length2': self.length2, 'num_measure': self.num_measure,
                'line1_x_begin': self.line1_x_begin,
                'line1_y_begin': self.line1_y_begin, 'line1_x_end': self.line1_x_end, 'line1_y_end': self.line1_y_end,
                'line2_x_begin': self.line2_x_begin, 'line2_y_begin': self.line2_y_begin,
                'line2_x_end': self.line2_x_end,
                'line2_y_end': self.line2_y_end, 'template_x': self.template_x, 'template_y': self.template_y,
                'template_line1_angle': self.template_line1_angle,
                'template_line2_angle': self.template_line2_angle}

    def _load_json(self, json):
        self._init = True
        for attr in json.keys():
            setattr(self, attr, json[attr])
        self._init = False

    def __repr__(self):
        if self.line1_x_begin is None:
            return f'length1:{self.length1:.1f}, length2:{self.length2:.1f}, num_measure:{int(self.num_measure)}'
        elif self.line1_x_begin is not None and self.template_line1_angle is None:
            return f'length1:{self.length1:.1f}, length2:{self.length2:.1f}, num_measure:{int(self.num_measure)}, \nline1_start:({self.line1_x_begin:.2f}, {self.line1_y_begin:.2f}), line1_end:({self.line1_x_end:.2f}, {self.line1_y_end:.2f}) \nline2_start:({self.line2_x_begin:.2f}, {self.line2_y_begin:.2f}), line2_end:({self.line2_x_end:.2f}, {self.line2_y_end:.2f})'
        else:
            return f'length1:{self.length1:.1f}, length2:{self.length2:.1f}, num_measure:{int(self.num_measure)}, \nline1_start:({self.line1_x_begin:.2f}, {self.line1_y_begin:.2f}), line1_end:({self.line1_x_end:.2f}, {self.line1_y_end:.2f}) \nline2_start:({self.line2_x_begin:.2f}, {self.line2_y_begin:.2f}), line2_end:({self.line2_x_end:.2f}, {self.line2_y_end:.2f}) \ntemplate point:({self.template_x:.2f}, {self.template_y:.2f}), template angle:({self.template_line1_angle:.2f}, {self.template_line2_angle:.2f})'

    def __setattr__(self, key, value):
        self.__dict__[key] = value
        if key not in ['_tool', '_init'] and not key.startswith('template') and not self._init and self._tool._set:
            self._tool._update_shape(event={'name': 'set', 'key': key, 'value': value})


class PyCaliperParam:
    def __init__(self, tool):
        self.edge = PyEdgeParam(tool)
        self.fit = PyFitParam(tool)

    def _get_json(self):
        return {'shape': self.shape._get_json(), 'edge': self.edge._get_json(),
                'fit': self.fit._get_json()}

    def _load_json(self, json):
        self.shape._load_json(json['shape'])
        self.edge._load_json(json['edge'])
        self.fit._load_json(json['fit'])

    def __repr__(self):
        s1 = str(self.shape)
        s2 = str(self.edge)
        s3 = str(self.fit)
        s = 'Shape Param: \n' + s1 + '\n' + 'Edge Param: \n' + s2 + '\n' + 'Fit Param: \n' + s3
        return s


class PyPointParam:
    def __init__(self, tool):
        self.shape = PyPointShapeParam(tool)
        self.edge = PyEdgeParam(tool)

    def _get_json(self):
        return {'shape': self.shape._get_json(), 'edge': self.edge._get_json()}

    def _load_json(self, json):
        self.shape._load_json(json['shape'])
        self.edge._load_json(json['edge'])

    def __repr__(self):
        s1 = str(self.shape)
        s2 = str(self.edge)
        s = 'Shape Param: \n' + s1 + '\n' + 'Edge Param: \n' + s2 + '\n'
        return s


class PyLineParam(PyCaliperParam):
    def __init__(self, tool):
        super().__init__(tool)
        self.shape = PyLineShapeParam(tool)


class PyCircleParam(PyCaliperParam):
    def __init__(self, tool):
        super().__init__(tool)
        self.shape = PyCircleShapeParam(tool)


class PyCounterParam(PyCaliperParam):
    def __init__(self, tool):
        super().__init__(tool)
        self.shape = PyCounterShapeParam(tool)


class PyPointResult:
    def __init__(self):
        self.x = 0
        self.y = 0
        self.find = False

    def __repr__(self):
        return f'find:{self.find}, point:({self.x:.2f}, {self.y:.2f})'


class PyLineResult:
    def __init__(self):
        self.x_begin = 0
        self.y_begin = 0
        self.x_end = 0
        self.y_end = 0
        self.score = 0
        self.find = False

    def __repr__(self):
        return f'find:{self.find}, start:({self.x_begin:.2f}, {self.y_begin:.2f}), end:({self.x_end:.2f}, {self.y_end:.2f}), score:{self.score:.2f}'


class PyCircleResult:
    def __init__(self):
        self.x = 0
        self.y = 0
        self.radius = 0
        self.score = 0
        self.find = False

    def __repr__(self):
        return f'find:{self.find}, center:({self.x:.2f}, {self.y:.2f}), radius:{self.radius:.2f}, score:{self.score:.2f}'


class PyCounterResult:
    def __init__(self):
        self.x = 0
        self.y = 0
        self.line1_t = 0
        self.line2_t = 0
        self.offset = [0, 0, 0]
        self.score = 0
        self.find = False

    def __repr__(self):
        return f'find:{self.find}\nintersection:({self.x:.2f}, {self.y:.2f}), score:{self.score:.2f} \nline1_angle: {self.line1_t:.2f}, line2_angle:{self.line2_t:.2f} \ndx:{self.offset[0]:.2f}, dy:{self.offset[1]:.2f}, dt:{self.offset[2]:.2f}'
