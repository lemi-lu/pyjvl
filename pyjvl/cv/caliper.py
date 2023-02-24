'''
Copyright (C) 2022 JABIL

'''

from ipywidgets import HBox, VBox, widgets, interactive, Layout
import matplotlib.pyplot as plt
import numpy as np
import cv2
import math
import copy
from pyjvl._C.libjvl import *
from .utils.caliper_ui import *
from .utils.caliper_param import *

__all__ = ['FindPointTool', 'FindLineTool', 'FindCircleTool', 'CrossLineAlignTool']


class FindPointTool(CaliperUI):
    def __init__(self, figsize=(9, 5), adsorb_pixed=10):
        super().__init__(figsize=figsize, adsorb_pixed=adsorb_pixed)
        self.param = PyPointParam(self)
        self.result = PyPointResult()
        self._c = FindPoint()
        self._c_class = FindPoint
        self.if_param_init = False
        self._update_edge({'name': 'set'})

    def _update_wh_coor(self):
        t = self.angle / 180 * math.pi
        w, h = self.w, self.h
        x, y = self._control_pts['center_coor'][0].item(), self._control_pts['center_coor'][1].item()
        dx = (w * math.cos(t) + h * math.sin(t)) / 2
        dy = (w * math.sin(t) - h * math.cos(t)) / 2
        new_x = dx + x
        new_y = dy + y
        self._control_pts['wh_coor'] = np.array((new_x, new_y))

    def _update_rotate_coor(self):
        t = self.angle / 180 * math.pi
        w, h = self.w, self.h
        x, y = self._control_pts['center_coor'][0].item(), self._control_pts['center_coor'][1].item()
        dx = h * math.sin(t) / 2
        dy = -h * math.cos(t) / 2
        new_x = dx + x
        new_y = dy + y
        self._control_pts['rotate_coor'] = np.array((new_x, new_y))

    def _calc_wh(self, new_pt):
        x, y = self._control_pts['center_coor'][0].item(), self._control_pts['center_coor'][1].item()
        a, b = new_pt[0].item() - x, new_pt[1].item() - y
        t = self.angle / 180 * math.pi
        w = abs(a * math.cos(t) + b * math.sin(t)) * 2
        h = abs(a * math.sin(t) - b * math.cos(t)) * 2
        return w, h

    def _calc_t(self, new_pt):
        v = self._control_pts['center_coor'] - new_pt
        t = math.atan2(v[1].item(), v[0].item()) * 180 / math.pi
        t = t - 90
        return t

    def _update_fit(self, event=None):
        pass

    def update_shape(self, run=False, **shape_dict):
        # To avoid changing the gui repeatedly, Support setting all shape parameters at one time
        self._set = False
        if 'length1' in shape_dict.keys():
            self.param.shape.length1 = shape_dict['length1']
        if 'length2' in shape_dict.keys():
            self.param.shape.length2 = shape_dict['length2']
        if 'x' in shape_dict.keys():
            self.param.shape.x = shape_dict['x']
        if 'y' in shape_dict.keys():
            self.param.shape.y = shape_dict['y']
        if 'angle' in shape_dict.keys():
            self.param.shape.angle = shape_dict['angle']
        self._set = True

        x, y = self.param.shape.x, self.param.shape.y
        w, h = abs(self.param.shape.length1) * 2, abs(self.param.shape.length2) * 2
        t = self.param.shape.angle

        # set _C object param
        sp = RotRect(x, y, w, h, t / 180 * math.pi)
        self._c.set_shape_param(sp)

        # set internal param
        self.w = w
        self.h = h
        self.angle = t

        if self.in_show:
            control_pts = {'center_coor': (x, y),
                           'rotate_coor': (0, 0), 'wh_coor': (0, 0)}
            self._set_control_pts(control_pts)
            self._update_wh_coor()
            self._update_rotate_coor()

            # set interface param
            self._unconnect()
            self._w_width.value = w // 2
            self._w_height.value = h // 2
            self._connect()
            if not run:
                self.update_widget()

        if run:
            self._run(None)

    def _update_shape(self, event=None):
        '''
        event['name'] = 'set': Modify internal and interface properties from param properties
        event['name'] = 'value': Modify internal and param properties from internal properties
        '''
        if event['name'] == 'set':
            self.update_shape()

        if event['name'] == 'value':
            # set param
            self._set = False
            self.param.shape.length1 = abs(self.w // 2)
            self.param.shape.length2 = abs(self.h // 2)
            self.param.shape.x = self._control_pts['center_coor'][0].item()
            self.param.shape.y = self._control_pts['center_coor'][1].item()
            self.param.shape.angle = self.angle
            self._set = True

            # set _C object param
            x = self._control_pts['center_coor'][0].item()
            y = self._control_pts['center_coor'][1].item()
            w = abs(self.w // 2)
            h = abs(self.h // 2)
            t = self.angle / 180 * math.pi
            sp = RotRect(x, y, w, h, t)
            self._c.set_shape_param(sp)

    def _update_control_pts(self, new_pt):
        super()._update_control_pts(new_pt, update_pt=False)
        if self._select_pt == 'center_coor':
            self._control_pts['center_coor'] = new_pt
            self._update_wh_coor()
            self._update_rotate_coor()
            self._update_shape({'name': 'value'})
            x, y = self._control_pts['center_coor'][0].item(), self._control_pts['center_coor'][1].item()
            self._output.value = f"center:{x:.2f}, {y:.2f}"
        elif self._select_pt == 'wh_coor':
            self._control_pts['wh_coor'] = new_pt
            self.w, self.h = self._calc_wh(new_pt)
            self._w_width.value = abs(int(self.w)) // 2
            self._w_height.value = abs(int(self.h)) // 2
            self._update_rotate_coor()
            self._update_shape({'name': 'value'})
            self._output.value = f'width:{self.w:.2f}, height:{self.h:.2f}'
        elif self._select_pt == 'rotate_coor':
            t = self._calc_t(new_pt)
            self.angle = t
            self._update_wh_coor()
            self._update_rotate_coor()
            self._update_shape({'name': 'value'})
            self._output.value = f'angle:{t:.2f}'

    def update_widget(self):
        parts = {}
        if not self._hide:
            # draw control pt
            for index, key in enumerate(self._control_pts.keys()):
                control_pt = self._control_pts[key]
                x, y = control_pt
                parts[f'control{index}'] = dict(type='circle', x=x, y=y, r=2.5, line_width=1, order=2,
                                                line_color='#006dff', fill_color='#006dff', fill=True)
            x = self._control_pts['center_coor'][0]
            y = self._control_pts['center_coor'][1]
            w = self.w
            h = self.h
            t = self.angle / 180 * math.pi
            parts[f'rectangle'] = dict(type='rectangle', x=x, y=y, w=w, h=h, t=t,
                                       line_width=1, line_color='#006dff')
        # draw result
        if self._show_result:
            if len(self._result.edges) != 0:
                x = self._result.edges[0].x
                y = self._result.edges[0].y
                parts['edge'] = dict(type='cross', x=x, y=y, r=3,
                                     line_width=1, line_color='#11bb55')
        self._update_fig(parts)

    def _get_result(self, c_result):
        result = copy.deepcopy(self.result)
        if len(c_result.edges) == 0:
            result.find = False
        else:
            result.find = True
            result.x = c_result.edges[0].x
            result.y = c_result.edges[0].y
        return result

    def _run(self, event):
        self._update_shape({'name': 'set'})
        self._update_edge({'name': 'set'})
        self._result = self._c.run(self.img)
        self.result = self._get_result(self._result)
        if self.in_show:
            self._show_result = True
            if len(self._result.edges) != 0:
                x = self._result.edges[0].x
                y = self._result.edges[0].y
                self._output.value = f'Find point! \n point: ({x:.2f},{y:.2f})\noffset:{self.offset}'
            else:
                self._output.value = f'Not find any point! please try angin\noffset:{self.offset}'
            self.update_widget()

    def _get_save_param(self):
        if self.offset is None:
            return self.param
        else:
            offset = self.offset
            new_param = PyPointParam(None)
            new_param._load_json(copy.deepcopy(self.param._get_json()))
            new_param.shape._init = True
            pt1 = (new_param.shape.x, new_param.shape.y)
            pt1 = self._reverse_offset_pt(pt1, offset)
            new_param.shape.x, new_param.shape.y = pt1
            new_param.shape.angle += offset[2]
            return new_param

    def _transform_by_offset(self):
        offset = self.offset
        if offset is not None:
            self.param.shape._init = True
            pt1 = (self.param.shape.x, self.param.shape.y)
            pt1 = self._offset_pt(pt1, offset)
            self.param.shape.x, self.param.shape.y = pt1
            self.param.shape.angle -= offset[2]
            self.param.shape._init = False

    def _update(self, name, width, height):
        if self._select_pt is None:
            self.w = width * 2
            self.h = height * 2
            self._update_shape({'name': 'value'})
            self._update_wh_coor()
            self._update_rotate_coor()
            if self._show_result:
                self._run(None)
            else:
                self.update_widget()

    def init_param(self):
        self.param.shape._init = True
        self.param.shape.x = self.img_w // 2
        self.param.shape.y = self.img_h // 2
        self.param.shape.angle = 0
        self.param.shape._init = False
        self.if_param_init = True

    def show(self, img, offset=None):
        super().show(img)
        if not self.if_param_init:
            self.init_param()

        if self.offset is not None:
            self.param._load_json(self._get_save_param()._get_json())
            self.offset = None
        if offset is not None:
            if type(offset) is list:
                self.offset = offset
                self._transform_by_offset()
            else:
                self.offset_func = offset
                self.offset = self.offset_func(self.img)
                self._transform_by_offset()

        self._update_shape({'name': 'set'})
        self._update_edge({'name': 'set'})

        box_layout = widgets.Layout(display='flex',
                                    flex_flow='column',
                                    align_items='flex-end',
                                    width='30%')

        box_layout1 = widgets.Layout(display='flex',
                                     flex_flow='column',
                                     align_items='flex-end',
                                     width='20%')

        w_edge = VBox([widgets.Label('Edge param:'), self._w_sigma, self._w_threshold,
                       self._w_select, self._w_transition, self._w_interpolation], layout=box_layout1)

        w_calc_result = VBox([self._w_run, self._output], layout=box_layout)
        w_fig = interactive(self._update, name=widgets.Label('Shape param:'),
                            width=self._w_width, height=self._w_height)

        if self.dataset is None:
            w_out = HBox([VBox([w_fig, self._w_hide]), w_edge, w_calc_result])
        else:
            w_show = HBox([self._w_backup, self._w_play, self._w_forward, self._w_img_slider])
            w_out = VBox([w_show, HBox([VBox([w_fig, self._w_hide]), w_edge, w_calc_result])])
        return w_out


class FindLineTool(CaliperUI):
    def __init__(self, figsize=(9, 5), adsorb_pixed=10):
        super().__init__(figsize=figsize, adsorb_pixed=adsorb_pixed)
        self.param = PyLineParam(self)
        self.result = PyLineResult()
        self._c = FindLine()
        self._c_class = FindLine
        self._origin_pt = np.zeros(2)
        self._origin_cpt = None
        self.if_param_init = False
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})

    def _select(self, cur_pt):
        match_better = super()._select(cur_pt)
        if match_better is None:
            st, et = self._control_pts['start_coor'], self._control_pts['end_coor']
            ac = et - st
            ab = cur_pt - et
            cb = cur_pt - st
            if np.abs(np.cross(ab, ac)) / np.linalg.norm(ac) <= self._adsorb_pixed and np.sum(ab * cb) <= 0:
                match_better = 'line'
                self._origin_pt = cur_pt
                self._origin_cpt = copy.deepcopy(self._control_pts)
        return match_better

    def update_shape(self, run=False, **shape_dict):
        self._set = True
        if 'num_measure' in shape_dict.keys():
            self.param.shape.num_measure = shape_dict['num_measure']
        if 'length1' in shape_dict.keys():
            self.param.shape.length1 = shape_dict['length1']
        if 'length2' in shape_dict.keys():
            self.param.shape.length2 = shape_dict['length2']
        if 'x_begin' in shape_dict.keys():
            self.param.shape.x_begin = shape_dict['x_begin']
        if 'y_begin' in shape_dict.keys():
            self.param.shape.y_begin = shape_dict['y_begin']
        if 'x_end' in shape_dict.keys():
            self.param.shape.x_end = shape_dict['x_end']
        if 'y_end' in shape_dict.keys():
            self.param.shape.y_end = shape_dict['y_end']
        self._set = False

        sp = FindLine.ShapeParam()
        sp.num_measures = self.param.shape.num_measure
        sp.length1 = abs(self.param.shape.length1)
        sp.length2 = abs(self.param.shape.length2)
        sp.line.x_begin = self.param.shape.x_begin
        sp.line.y_begin = self.param.shape.y_begin
        sp.line.x_end = self.param.shape.x_end
        sp.line.y_end = self.param.shape.y_end
        self._c.set_shape_param(sp)
        self.w = abs(self.param.shape.length1) * 2
        self.h = abs(self.param.shape.length2) * 2
        self.num_measure = self.param.shape.num_measure

        if self.in_show:
            # set internal param
            rectangles = []
            for rect in self._c.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.rectangles = rectangles
            control_pts = {'start_coor': (self.param.shape.x_begin, self.param.shape.y_begin),
                           'end_coor': (self.param.shape.x_end, self.param.shape.y_end), 'wh_coor': (0, 0)}
            self._set_control_pts(control_pts)
            self._update_wh_coor()

            # set interface param
            self._unconnect()
            self._w_width.value = abs(self.param.shape.length1)
            self._w_height.value = abs(self.param.shape.length2)
            self._w_num.value = self.num_measure
            self._connect()
            if not run:
                self.update_widget()
        if run:
            self._run(None)

    def _update_shape(self, event=None):
        if event['name'] == 'set':
            self.update_shape()

        if event['name'] == 'value':
            # set param
            self._set = False
            self.param.shape.length1 = abs(self.w // 2)
            self.param.shape.length2 = abs(self.h // 2)
            self.param.shape.num_measure = self.num_measure
            self.param.shape.x_begin = self._control_pts['start_coor'][0]
            self.param.shape.y_begin = self._control_pts['start_coor'][1]
            self.param.shape.x_end = self._control_pts['end_coor'][0]
            self.param.shape.y_end = self._control_pts['end_coor'][1]
            self._set = True

            # set _C object param
            sp = FindLine.ShapeParam()
            sp.num_measures = self.num_measure
            sp.length1 = abs(self.w // 2)
            sp.length2 = abs(self.h // 2)
            sp.line.x_begin = self._control_pts['start_coor'][0]
            sp.line.y_begin = self._control_pts['start_coor'][1]
            sp.line.x_end = self._control_pts['end_coor'][0]
            sp.line.y_end = self._control_pts['end_coor'][1]
            self._c.set_shape_param(sp)

            # set internal param
            rectangles = []
            for rect in self._c.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.rectangles = rectangles

    def _update_control_pts(self, new_pt):
        super()._update_control_pts(new_pt, update_pt=False)
        if self._select_pt in ['start_coor', 'end_coor']:
            self._control_pts[self._select_pt] = new_pt
            x1, y1 = self._control_pts["start_coor"]
            x2, y2 = self._control_pts["end_coor"]
            self._output.value = f'start:({int(x1)}, {int(y1)}) \n end:({int(x2)}, {int(y2)})'
            self._update_shape({'name': 'value'})
            self._update_wh_coor()
        elif self._select_pt == 'wh_coor':
            self._control_pts["wh_coor"] = new_pt
            self.w, self.h = self._calc_wh(new_pt)
            self._output.value = f'length1:{self.w / 2:.2f} \n length2:{self.h / 2:.2f}'
            self._w_width.value = abs(int(self.w)) // 2
            self._w_height.value = abs(int(self.h)) // 2
            self._update_shape({'name': 'value'})
        elif self._select_pt == 'line':
            op = new_pt - self._origin_pt
            for key in self._control_pts.keys():
                self._control_pts[key] = self._origin_cpt[key] + op
            self._update_shape({'name': 'value'})
            self._output.value = f'dx:{op[0].item():.2f}, dy:{op[1].item():.2f}'

    def update_widget(self):
        start_coor = self._control_pts['start_coor']
        end_coor = self._control_pts['end_coor']
        center = (start_coor + end_coor) / 2
        arrow_begin_x = center[0].item()
        arrow_begin_y = center[1].item()
        arrow_v = end_coor - start_coor
        arrow_v = arrow_v / np.sqrt(np.sum((arrow_v * arrow_v))) * 15
        arrow_vx = arrow_v[0].item()
        arrow_vy = arrow_v[1].item()
        arrow_vx2 = -arrow_vy
        arrow_vy2 = arrow_vx
        parts = {}
        edge_point_list = []

        if not self._hide:
            # draw control pt
            for index, key in enumerate(self._control_pts.keys()):
                control_pt = self._control_pts[key]
                x, y = control_pt
                parts[f'control{index}'] = dict(type='circle', x=x, y=y, r=2.5, line_width=1,
                                                line_color='#006dff', fill_color='#006dff', fill=True)

            # draw rectangles
            for index, rect in enumerate(self.rectangles):
                x, y, w, h, t = rect
                parts[f'rectangle{index}'] = dict(type='rectangle', x=x, y=y, w=w, h=h, t=t,
                                                  line_width=2, line_color='#006dff', fill=False)

            # draw line
            parts['line'] = dict(type='line', begin_x=start_coor[0], end_x=end_coor[0],
                                 begin_y=start_coor[1], end_y=end_coor[1], line_style='-',
                                 line_width=1, line_color='gold')

            # draw arrow
            parts['arrow1'] = dict(type='arrow', x=arrow_begin_x, y=arrow_begin_y, vx=arrow_vx, vy=arrow_vy,
                                   line_width=10, line_color='#ff00ba', fill_color='#ff00ba', fill=False, order=4)
            parts['arrow2'] = dict(type='arrow', x=arrow_begin_x, y=arrow_begin_y, vx=arrow_vx2, vy=arrow_vy2,
                                   line_width=10, line_color='#ff00ba', fill_color='#ff00ba', fill=False, order=4)

        # draw result
        if self._show_result:
            # draw result line
            if self._result.find:
                parts['line_result'] = dict(type='line', begin_x=self._result.line.x_begin,
                                            end_x=self._result.line.x_end,
                                            begin_y=self._result.line.y_begin, end_y=self._result.line.y_end,
                                            line_style='--',
                                            line_width=2, line_color='#11bb55')

            # draw edges
            for index, edge_point in enumerate(self._result.edges):
                if edge_point.used:
                    color = '#59ff00'
                else:
                    color = '#ff4400'
                parts[f'edge_{index}'] = dict(type='cross', x=edge_point.x, y=edge_point.y,
                                              r=3, line_color=color, line_width=1)
        self._update_fig(parts)

    def _get_result(self, c_result):
        result = copy.deepcopy(self.result)
        result.find = c_result.find
        result.score = c_result.score
        result.x_begin = c_result.line.x_begin
        result.x_end = c_result.line.x_end
        result.y_begin = c_result.line.y_begin
        result.y_end = c_result.line.y_end
        return result

    def _run(self, event):
        self._update_shape({'name': 'set'})
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})
        self._show_result = True
        self._result = self._c.run(self.img)
        self.result = self._get_result(self._result)

        if self.in_show:
            score = self._result.score
            if self._result.find:
                x1 = self._result.line.x_begin
                y1 = self._result.line.y_begin
                x2 = self._result.line.x_end
                y2 = self._result.line.y_end
                length = self._get_d(np.array([x1, y1]), np.array([x2, y2]))
                self._output.value = f'Find line! \n Begin coord: ({x1:.2f},{y1:.2f}) \n End coord:({x2:.2f},{y2:.2f}) \n length:{length:.2f} \n Score:{score:.2f}\noffset:{self.offset}'
            else:
                self._output.value = f'Not find any line! please try angin \n current scores:{score:.2f}\noffset:{self.offset}'
            self.update_widget()

    def _get_save_param(self):
        if self.offset is None:
            return self.param
        else:
            offset = self.offset
            new_param = PyLineParam(None)
            new_param._load_json(copy.deepcopy(self.param._get_json()))
            new_param.shape._init = True
            pt1 = (new_param.shape.x_begin, new_param.shape.y_begin)
            pt2 = (new_param.shape.x_end, new_param.shape.y_end)
            pt1 = self._reverse_offset_pt(pt1, offset)
            pt2 = self._reverse_offset_pt(pt2, offset)
            new_param.shape.x_begin, new_param.shape.y_begin = pt1
            new_param.shape.x_end, new_param.shape.y_end = pt2
            return new_param

    def _transform_by_offset(self):
        offset = self.offset
        if offset is not None:
            self.param.shape._init = True
            pt1 = (self.param.shape.x_begin, self.param.shape.y_begin)
            pt2 = (self.param.shape.x_end, self.param.shape.y_end)
            pt1 = self._offset_pt(pt1, offset)
            pt2 = self._offset_pt(pt2, offset)
            self.param.shape.x_begin, self.param.shape.y_begin = pt1
            self.param.shape.x_end, self.param.shape.y_end = pt2
            self.param.shape._init = False

    def init_param(self):
        self.param.shape._init = True
        self.param.shape.x_begin = self.img_w * 0.2
        self.param.shape.y_begin = self.img_h // 2
        self.param.shape.x_end = self.img_w * 0.8
        self.param.shape.y_end = self.img_h // 2
        self.param.shape._init = False
        self.if_param_init = True

    def show(self, img, offset=None):
        super().show(img)
        if not self.if_param_init:
            self.init_param()

        if self.offset is not None:
            self.param._load_json(self._get_save_param()._get_json())
            self.offset = None
        if offset is not None:
            if type(offset) is list:
                self.offset = offset
                self._transform_by_offset()
            else:
                self.offset_func = offset
                self.offset = self.offset_func(self.img)
                self._transform_by_offset()

        self._update_shape({'name': 'set'})
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})

        box_layout = widgets.Layout(display='flex',
                                    flex_flow='column',
                                    align_items='flex-end',
                                    width='30%')

        box_layout1 = widgets.Layout(display='flex',
                                     flex_flow='column',
                                     align_items='flex-end',
                                     width='20%')

        w_edge = VBox([widgets.Label('Edge param:'), self._w_sigma, self._w_threshold,
                       self._w_select, self._w_transition, self._w_interpolation], layout=box_layout1)

        w_fit = VBox([widgets.Label('Fit param:'), self._w_min_score, self._w_distance_threshold,
                      self._w_max_num_iterations, self._w_hide], layout=box_layout1)

        w_calc_result = VBox([self._w_run, self._output], layout=box_layout)
        w_fig = interactive(self._update, name=widgets.Label('Shape param:'),
                            width=self._w_width, height=self._w_height, num_measure=self._w_num)
        if self.dataset is None:
            w_out = HBox([w_fig, w_edge, w_fit, w_calc_result])
        else:
            w_show = HBox([self._w_backup, self._w_play, self._w_forward, self._w_img_slider])
            w_out = VBox([w_show, HBox([w_fig, w_edge, w_fit, w_calc_result])])
        return w_out


class FindCircleTool(CaliperUI):
    def __init__(self, figsize=(9, 5), adsorb_pixed=10):
        super().__init__(figsize=figsize, adsorb_pixed=adsorb_pixed)
        self._origin_pt = np.zeros(2)
        self._origin_cpt = None
        self.result = PyCircleResult()
        self._select_mode = 'Three_Points'
        self._c = FindCircle()
        self._c_class = FindCircle
        self.param = PyCircleParam(self)
        self.if_param_init = False
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})

    def _calc_circle(self):
        p1 = self._control_pts['start_coor']
        p2 = self._control_pts['middle_coor']
        p3 = self._control_pts['end_coor']
        # 特殊情况，起始终止接近
        if self._select_mode == 'Two_Points':
            center = (p3 + p2) / 2
            cx, cy = center
            r = (np.linalg.norm(p3 - p2)) / 2
        else:
            x, y, z = p1[0] + p1[1] * 1j, p2[0] + p2[1] * 1j, p3[0] + p3[1] * 1j
            w = (z - x) / (y - x)
            c = (x - y) * (w - abs(w) ** 2) / 2j / w.imag - x
            cx, cy, r = round(-c.real, 5), round(-c.imag, 5), abs(c + x)

        if self._select_mode == 'Two_Points':
            start_t = math.atan2(p1[1] - cy, p1[0] - cx) * 180 / math.pi
            end_t = start_t + 0.01
        elif self._vd > 0:
            start_t = math.atan2(p1[1] - cy, p1[0] - cx) * 180 / math.pi
            end_t = math.atan2(p3[1] - cy, p3[0] - cx) * 180 / math.pi
        else:
            start_t = math.atan2(p3[1] - cy, p3[0] - cx) * 180 / math.pi
            end_t = math.atan2(p1[1] - cy, p1[0] - cx) * 180 / math.pi
        self.cx = float(cx)
        self.cy = float(cy)
        self.r = float(r)
        self.start_t = -float(start_t)
        self.end_t = -float(end_t)

    def _get_vd(self, new_pt):
        p1, p2 = self._control_pts['start_coor'], self._control_pts['end_coor']
        p3 = new_pt
        if self._select_mode == 'Two_Points':
            self._vd = np.linalg.norm(p3 - p2)
        else:
            v_ab = p3 - p1
            v_ac = p2 - p1
            vd = np.cross(v_ab, v_ac) / np.linalg.norm(v_ac)
            if abs(vd) <= 1e-3:
                if vd < 0:
                    self._vd = 0.001
                else:
                    self._vd = -0.001
            else:
                self._vd = -vd.item()

    def _update_middle(self):
        p1, p2 = self._control_pts['start_coor'], self._control_pts['end_coor']
        v_ab = p2 - p1
        center = (p1 + p2) / 2
        rv_ab = v_ab[::-1] * np.array([1, -1])
        v = rv_ab * self._vd / np.linalg.norm(v_ab)
        self._control_pts['middle_coor'] = center - v

    def _recalc_control_pts(self):
        vx1, vy1 = self.r * math.cos(-self.start_t / 180 * math.pi) + self.cx, self.r * math.sin(
            -self.start_t / 180 * math.pi) + self.cy
        vx2, vy2 = self.r * math.cos(-self.end_t / 180 * math.pi) + self.cx, self.r * math.sin(
            -self.end_t / 180 * math.pi) + self.cy
        mid_t = (self.start_t + self.end_t) / 2
        vx3, vy3 = self.r * math.cos(-mid_t / 180 * math.pi) + self.cx, self.r * math.sin(
            -mid_t / 180 * math.pi) + self.cy
        self._control_pts['start_coor'] = np.array([vx1, vy1])
        self._control_pts['end_coor'] = np.array([vx2, vy2])
        self._control_pts['middle_coor'] = np.array([vx3, vy3])
        self._get_vd(self._control_pts['middle_coor'])
        self._update_wh_coor()

    def update_shape(self, run=False, **shape_dict):
        self._set = True
        if 'num_measure' in shape_dict.keys():
            self.param.shape.num_measure = shape_dict['num_measure']
        if 'length1' in shape_dict.keys():
            self.param.shape.length1 = shape_dict['length1']
        if 'length2' in shape_dict.keys():
            self.param.shape.length2 = shape_dict['length2']
        if 'start_t' in shape_dict.keys():
            self.param.shape.start_t = shape_dict['start_t']
        if 'end_t' in shape_dict.keys():
            self.param.shape.end_t = shape_dict['end_t']
        if 'x' in shape_dict.keys():
            self.param.shape.x = shape_dict['x']
        if 'y' in shape_dict.keys():
            self.param.shape.y = shape_dict['y']
        if 'radius' in shape_dict.keys():
            self.param.shape.radius = shape_dict['radius']
        self._set = False
        sp = FindCircle.ShapeParam()
        sp.num_measures = self.param.shape.num_measure
        sp.length1 = abs(self.param.shape.length1)
        sp.length2 = abs(self.param.shape.length2)
        sp.arc.start_phi = np.deg2rad(self.param.shape.start_t)
        sp.arc.end_phi = np.deg2rad(self.param.shape.end_t)
        sp.arc.point_order = Arc.PointOrderPositive
        sp.arc.x = self.param.shape.x
        sp.arc.y = self.param.shape.y
        sp.arc.radius = self.param.shape.radius
        self._c.set_shape_param(sp)
        self.w = abs(self.param.shape.length1) * 2
        self.h = abs(self.param.shape.length2) * 2
        self.num_measure = self.param.shape.num_measure

        if self.in_show:
            # set internal param
            rectangles = []
            for rect in self._c.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.rectangles = rectangles

            self.start_t = self.param.shape.start_t
            self.end_t = self.param.shape.end_t
            if self.end_t <= self.start_t:
                self.end_t += 360
            self.cx = self.param.shape.x
            self.cy = self.param.shape.y
            self.r = self.param.shape.radius
            control_pts = {'start_coor': (0, 0), 'end_coor': (0, 0), 'middle_coor': (0, 0), 'wh_coor': (0, 0)}
            self._set_control_pts(control_pts)
            self._recalc_control_pts()

            # set interface param
            self._unconnect()
            self._w_width.value = self.param.shape.length1
            self._w_height.value = self.param.shape.length2
            self._w_num.value = self.num_measure
            self._connect()
            if not run:
                self.update_widget()

        if run:
            self._run(None)

    def _update_shape(self, event=None):
        if event['name'] == 'set':
            self.update_shape()

        if event['name'] == 'value':
            # set param
            self._set = False
            self.param.shape.length1 = abs(self.w // 2)
            self.param.shape.length2 = abs(self.h // 2)
            self.param.shape.num_measure = self.num_measure
            self.param.shape.start_t = self.start_t
            if self.end_t <= self.start_t:
                self.end_t += 360
            self.param.shape.end_t = self.end_t
            self.param.shape.x = self.cx
            self.param.shape.y = self.cy
            self.param.shape.radius = self.r
            self._set = True

            # set _C object param
            sp = FindCircle.ShapeParam()
            sp.num_measures = self.num_measure
            sp.length1 = abs(self.w // 2)
            sp.length2 = abs(self.h // 2)
            sp.arc.start_phi = np.deg2rad(self.start_t)
            sp.arc.end_phi = np.deg2rad(self.end_t)
            sp.arc.point_order = Arc.PointOrderPositive
            sp.arc.x = self.cx
            sp.arc.y = self.cy
            sp.arc.radius = self.r
            self._c.set_shape_param(sp)
            rectangles = []
            for rect in self._c.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.rectangles = rectangles

            # set internal param
            self._recalc_control_pts()

    def _select(self, cur_pt):
        match_better = super()._select(cur_pt)
        if match_better is None:
            st, et = self.start_t, self.end_t
            if st < 0:
                st += 360
            if et < 0:
                et += 360
            if et < st:
                et += 360
            ct = -math.atan2(cur_pt[1] - self.cy, cur_pt[0] - self.cx) * 180 / math.pi
            if ct < 0:
                ct += 360
            if ct < st:
                ct += 360
            if self.r - np.linalg.norm(np.array([self.cx, self.cy]) - cur_pt) <= self._adsorb_pixed and ct <= et:
                match_better = 'arc'
                self._origin_pt = cur_pt
                self._origin_cpt = copy.deepcopy(self._control_pts)
        return match_better

    def _update_control_pts(self, new_pt):
        super()._update_control_pts(new_pt, update_pt=False)
        if self._select_pt == 'start_coor':
            d = self._get_d(self._control_pts['end_coor'], new_pt)
            if d <= 5:
                self._select_mode = 'Two_Points'
                self._control_pts['start_coor'] = self._control_pts['end_coor']
            else:
                self._select_mode = 'Three_Points'
                self._control_pts[self._select_pt] = new_pt
                self._update_middle()
            xs, ys = self._control_pts['start_coor']
            self._output.value = f'start:({xs.item():.2f},{ys.item():.2f})'
            self._calc_circle()
            self._update_shape({'name': 'value'})
            self._update_wh_coor()
        elif self._select_pt == 'end_coor':
            d = self._get_d(self._control_pts['start_coor'], new_pt)
            if d <= 5:
                self._select_mode = 'Two_Points'
                self._control_pts['end_coor'] = self._control_pts['start_coor']
            else:
                self._select_mode = 'Three_Points'
                self._control_pts[self._select_pt] = new_pt
                self._update_middle()
            xs, ys = self._control_pts['end_coor']
            self._output.value = f'end:({xs.item():.2f},{ys.item():.2f})'
            self._calc_circle()
            self._update_shape({'name': 'value'})
            self._update_wh_coor()
        elif self._select_pt == 'middle_coor':
            if self._select_mode == 'Two_Points':
                self._control_pts['middle_coor'] = new_pt
                self._get_vd(new_pt)
            else:
                self._get_vd(new_pt)
                self._update_middle()
            self._calc_circle()
            self._update_shape({'name': 'value'})
            self._update_wh_coor()
            xs, ys = self._control_pts['middle_coor']
            self._output.value = f'middle:({xs.item():.2f},{ys.item():.2f})'
        elif self._select_pt == 'wh_coor':
            self._control_pts['wh_coor'] = new_pt
            self.w, self.h = self._calc_wh(new_pt)
            self._w_width.value = abs(int(self.w)) // 2
            self._w_height.value = abs(int(self.h)) // 2
            self._update_shape({'name': 'value'})
            self._output.value = f'length1:{self.w / 2:.2f}, length2:{self.h / 2:.2f}'
        elif self._select_pt == 'arc':
            op = new_pt - self._origin_pt
            for key in self._control_pts.keys():
                self._control_pts[key] = self._origin_cpt[key] + op
            self._calc_circle()
            self._update_shape({'name': 'value'})
            self._output.value = f'dx:{op[0].item():.2f}, dy:{op[1].item():.2f}'

    def update_widget(self):
        parts = {}
        if not self._hide:
            # draw control pt
            for index, key in enumerate(self._control_pts.keys()):
                control_pt = self._control_pts[key]
                x, y = control_pt
                parts[f'control{index}'] = dict(type='circle', x=x, y=y, r=2.5, line_width=1, order=2,
                                                line_color='#006dff', fill_color='#006dff', fill=True)
            parts[f'arc'] = dict(type='arc', x=self.cx, y=self.cy, r=self.r, line_width=1,
                                 start_t=self.start_t, end_t=self.end_t, line_color='gold')

            # draw rectangles
            for index, rect in enumerate(self.rectangles):
                x, y, w, h, t = rect
                parts[f'rectangle{index}'] = dict(type='rectangle', x=x, y=y, w=w, h=h, t=t,
                                                  line_width=2, line_color='#006dff', fill=False)
        # draw result
        if self._show_result:
            # draw result line
            if self._result.find:
                cx = self._result.circle.x
                cy = self._result.circle.y
                r = self._result.circle.radius
                parts['circle_result'] = dict(type='circle', x=cx, y=cy, r=r, line_style='--',
                                              fill=False, line_width=2, line_color='#11bb55')

            # draw edges
            for index, edge_point in enumerate(self._result.edges):
                if edge_point.used:
                    color = '#59ff00'
                else:
                    color = '#ff4400'
                parts[f'edge_{index}'] = dict(type='cross', x=edge_point.x, y=edge_point.y,
                                              r=3, line_color=color, line_width=1)
        self._update_fig(parts)

    def _get_result(self, c_result):
        result = copy.deepcopy(self.result)
        result.find = c_result.find
        result.score = c_result.score
        result.x = c_result.circle.x
        result.y = c_result.circle.y
        result.radius = c_result.circle.radius
        return result

    def _run(self, event):
        self._update_shape({'name': 'set'})
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})
        self._show_result = True
        self._result = self._c.run(self.img)
        self.result = self._get_result(self._result)

        if self.in_show:
            score = self._result.score
            if self._result.find:
                cx = self._result.circle.x
                cy = self._result.circle.y
                r = self._result.circle.radius
                self._output.value = f'Find circle! \n Center: ({cx:.2f},{cy:.2f}) \n Radius:({r:.2f}) \n Score:{score:.2f}\noffset:{self.offset}'
            else:
                self._output.value = f'Not find any line! please try angin \n current scores:{score:.2f}\noffset:{self.offset}'
            self.update_widget()

    def _get_save_param(self):
        if self.offset is None:
            return self.param
        else:
            offset = self.offset
            new_param = PyCircleParam(None)
            new_param._load_json(copy.deepcopy(self.param._get_json()))
            new_param.shape._init = True
            pt1 = (new_param.shape.x, new_param.shape.y)
            pt1 = self._reverse_offset_pt(pt1, offset)
            new_param.shape.x, new_param.shape.y = pt1
            new_param.shape.start_t -= offset[2]
            new_param.shape.end_t -= offset[2]
            return new_param

    def _transform_by_offset(self):
        offset = self.offset
        if offset is not None:
            self.param.shape._init = True
            pt1 = (self.param.shape.x, self.param.shape.y)
            pt1 = self._offset_pt(pt1, offset)
            self.param.shape.x, self.param.shape.y = pt1
            self.param.shape.start_t += offset[2]
            self.param.shape.end_t += offset[2]
            self.param.shape._init = False

    def init_param(self):
        self.param.shape._init = True
        self.param.shape.x = self.img_w // 2
        self.param.shape.y = self.img_h // 2
        self.param.shape.radius = self.img_w * 0.3
        self.param.shape.start_t = 0
        self.param.shape.end_t = 180
        self.param.shape._init = False
        self.if_param_init = True

    def show(self, img, offset=None):
        super().show(img)
        self._w_num.min = 4
        if not self.if_param_init:
            self.init_param()

        if self.offset is not None:
            self.param._load_json(self._get_save_param()._get_json())
            self.offset = None
        if offset is not None:
            if type(offset) is list:
                self.offset = offset
                self._transform_by_offset()
            else:
                self.offset_func = offset
                self.offset = self.offset_func(self.img)
                self._transform_by_offset()

        self._update_shape({'name': 'set'})
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})

        box_layout = widgets.Layout(display='flex',
                                    flex_flow='column',
                                    align_items='flex-end',
                                    width='30%')

        box_layout1 = widgets.Layout(display='flex',
                                     flex_flow='column',
                                     align_items='flex-end',
                                     width='20%')

        w_edge = VBox([widgets.Label('Edge param:'), self._w_sigma, self._w_threshold,
                       self._w_select, self._w_transition, self._w_interpolation], layout=box_layout1)

        w_fit = VBox([widgets.Label('Fit param:'), self._w_min_score, self._w_distance_threshold,
                      self._w_max_num_iterations, self._w_hide], layout=box_layout1)

        w_calc_result = VBox([self._w_run, self._output], layout=box_layout)
        w_fig = interactive(self._update, name=widgets.Label('Shape param:'),
                            width=self._w_width, height=self._w_height, num_measure=self._w_num)

        if self.dataset is None:
            w_out = HBox([w_fig, w_edge, w_fit, w_calc_result])
        else:
            w_show = HBox([self._w_backup, self._w_play, self._w_forward, self._w_img_slider])
            w_out = VBox([w_show, HBox([w_fig, w_edge, w_fit, w_calc_result])])
        return w_out


class CrossLineAlignTool(CaliperUI):
    def __init__(self, figsize=(9, 5), adsorb_pixed=10):
        super().__init__(figsize=figsize, adsorb_pixed=adsorb_pixed)
        self.param = PyCounterParam(self)
        self.result = PyCounterResult()
        self._c_line1 = FindLine()
        self._c_line2 = FindLine()
        self._c_class = FindLine
        self._origin_pt = np.zeros(2)
        self._origin_cpt = None
        self.if_param_init = False
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})

    def _select(self, cur_pt):
        match_better = super()._select(cur_pt)
        if match_better is None:
            st, et = self._control_pts['line1_start_coor'], self._control_pts['line1_end_coor']
            ac = et - st
            ab = cur_pt - et
            cb = cur_pt - st
            if np.abs(np.cross(ab, ac)) / np.linalg.norm(ac) <= self._adsorb_pixed and np.sum(ab * cb) <= 0:
                match_better = 'line1'
                self._origin_pt = cur_pt
                self._origin_cpt = copy.deepcopy(self._control_pts)

            st, et = self._control_pts['line2_start_coor'], self._control_pts['line2_end_coor']
            ac = et - st
            ab = cur_pt - et
            cb = cur_pt - st
            if np.abs(np.cross(ab, ac)) / np.linalg.norm(ac) <= self._adsorb_pixed and np.sum(ab * cb) <= 0:
                match_better = 'line2'
                self._origin_pt = cur_pt
                self._origin_cpt = copy.deepcopy(self._control_pts)
        return match_better

    def _update_wh_coor(self, field='all'):
        local = len(self.line1_rectangles) // 2
        l1_rect = self.line1_rectangles[local]
        l2_rect = self.line2_rectangles[local]
        x1, y1, w1, h1, t1 = l1_rect
        x2, y2, w2, h2, t2 = l2_rect

        dx1 = (w1 * math.cos(t1) + h1 * math.sin(t1)) / 2
        dy1 = (w1 * math.sin(t1) - h1 * math.cos(t1)) / 2
        new_x1 = dx1 + x1
        new_y1 = dy1 + y1

        dx2 = (w2 * math.cos(t2) + h2 * math.sin(t2)) / 2
        dy2 = (w2 * math.sin(t2) - h2 * math.cos(t2)) / 2
        new_x2 = dx2 + x2
        new_y2 = dy2 + y2

        if field == 'all':
            self._control_pts['line1_wh_coor'] = np.array((new_x1, new_y1))
            self._control_pts['line2_wh_coor'] = np.array((new_x2, new_y2))
        elif field == 'line1':
            self._control_pts['line1_wh_coor'] = np.array((new_x1, new_y1))
        elif field == 'line2':
            self._control_pts['line2_wh_coor'] = np.array((new_x2, new_y2))

    def _calc_wh(self, wh_coor, cur_pt):
        local = len(self.line1_rectangles) // 2
        if cur_pt == 'line1_wh_coor':
            rect = self.line1_rectangles[local]
            x, y, w, h, t = rect
            a, b = wh_coor[0].item() - x, wh_coor[1].item() - y
            w = abs(a * math.cos(t) + b * math.sin(t)) * 2
            h = abs(a * math.sin(t) - b * math.cos(t)) * 2
            return w, h
        else:
            rect = self.line2_rectangles[local]
            x, y, w, h, t = rect
            a, b = wh_coor[0].item() - x, wh_coor[1].item() - y
            w = abs(a * math.cos(t) + b * math.sin(t)) * 2
            h = abs(a * math.sin(t) - b * math.cos(t)) * 2
            return w, h

    def update_shape(self, run=False, **shape_dict):
        self._set = True
        if 'num_measure' in shape_dict.keys():
            self.param.shape.num_measure = shape_dict['num_measure']
        if 'length1' in shape_dict.keys():
            self.param.shape.length1 = shape_dict['length1']
        if 'length2' in shape_dict.keys():
            self.param.shape.length2 = shape_dict['length2']
        if 'line1_x_begin' in shape_dict.keys():
            self.param.shape.line1_x_begin = shape_dict['line1_x_begin']
        if 'line1_y_begin' in shape_dict.keys():
            self.param.shape.line1_y_begin = shape_dict['line1_y_begin']
        if 'line1_x_end' in shape_dict.keys():
            self.param.shape.line1_x_end = shape_dict['line1_x_end']
        if 'y' in shape_dict.keys():
            self.param.shape.line1_y_end = shape_dict['line1_y_end']
        if 'line2_x_begin' in shape_dict.keys():
            self.param.shape.line2_x_begin = shape_dict['line2_x_begin']
        if 'line2_y_begin' in shape_dict.keys():
            self.param.shape.line2_y_begin = shape_dict['line2_y_begin']
        if 'line2_x_end' in shape_dict.keys():
            self.param.shape.line2_x_end = shape_dict['line2_x_end']
        if 'line2_x_end' in shape_dict.keys():
            self.param.shape.line2_y_end = shape_dict['line2_y_end']
        self._set = False
        # set _C object param
        sp1 = FindLine.ShapeParam()
        sp1.num_measures = self.param.shape.num_measure
        sp1.length1 = abs(self.param.shape.length1)
        sp1.length2 = abs(self.param.shape.length2)
        sp1.line.x_begin = self.param.shape.line1_x_begin
        sp1.line.y_begin = self.param.shape.line1_y_begin
        sp1.line.x_end = self.param.shape.line1_x_end
        sp1.line.y_end = self.param.shape.line1_y_end
        self._c_line1.set_shape_param(sp1)

        sp2 = FindLine.ShapeParam()
        sp2.num_measures = self.param.shape.num_measure
        sp2.length1 = abs(self.param.shape.length1)
        sp2.length2 = abs(self.param.shape.length2)
        sp2.line.x_begin = self.param.shape.line2_x_begin
        sp2.line.y_begin = self.param.shape.line2_y_begin
        sp2.line.x_end = self.param.shape.line2_x_end
        sp2.line.y_end = self.param.shape.line2_y_end
        self._c_line2.set_shape_param(sp2)

        # set internal param
        if self.in_show:
            rectangles = []
            for rect in self._c_line1.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.line1_rectangles = rectangles

            rectangles = []
            for rect in self._c_line2.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.line2_rectangles = rectangles

            self.w = abs(self.param.shape.length1) * 2
            self.h = abs(self.param.shape.length2) * 2
            self.num_measure = self.param.shape.num_measure
            control_pts = {'line1_start_coor': (self.param.shape.line1_x_begin, self.param.shape.line1_y_begin),
                           'line1_end_coor': (self.param.shape.line1_x_end, self.param.shape.line1_y_end),
                           'line1_wh_coor': (0, 0),
                           'line2_start_coor': (self.param.shape.line2_x_begin, self.param.shape.line2_y_begin),
                           'line2_end_coor': (self.param.shape.line2_x_end, self.param.shape.line2_y_end),
                           'line2_wh_coor': (0, 0), }
            self._set_control_pts(control_pts)
            self._update_wh_coor()

            # set interface param
            self._unconnect()
            self._w_width.value = abs(self.param.shape.length1)
            self._w_height.value = abs(self.param.shape.length2)
            self._w_num.value = self.num_measure
            self._connect()
            if not run:
                self.update_widget()

        if run:
            self._run(None)

    def _update_shape(self, event=None):
        if event['name'] == 'set':
            self.update_shape()

        if event['name'] == 'value':
            # set param
            self._set = False
            self.param.shape.length1 = abs(self.w // 2)
            self.param.shape.length2 = abs(self.h // 2)
            self.param.shape.num_measure = self.num_measure
            self.param.shape.line1_x_begin = self._control_pts['line1_start_coor'][0]
            self.param.shape.line1_y_begin = self._control_pts['line1_start_coor'][1]
            self.param.shape.line1_x_end = self._control_pts['line1_end_coor'][0]
            self.param.shape.line1_y_end = self._control_pts['line1_end_coor'][1]
            self.param.shape.line2_x_begin = self._control_pts['line2_start_coor'][0]
            self.param.shape.line2_y_begin = self._control_pts['line2_start_coor'][1]
            self.param.shape.line2_x_end = self._control_pts['line2_end_coor'][0]
            self.param.shape.line2_y_end = self._control_pts['line2_end_coor'][1]
            self._set = True

            # set _C object param
            sp1 = FindLine.ShapeParam()
            sp1.num_measures = self.num_measure
            sp1.length1 = abs(self.w // 2)
            sp1.length2 = abs(self.h // 2)
            sp1.line.x_begin = self._control_pts['line1_start_coor'][0]
            sp1.line.y_begin = self._control_pts['line1_start_coor'][1]
            sp1.line.x_end = self._control_pts['line1_end_coor'][0]
            sp1.line.y_end = self._control_pts['line1_end_coor'][1]
            self._c_line1.set_shape_param(sp1)

            sp2 = FindLine.ShapeParam()
            sp2.num_measures = self.num_measure
            sp2.length1 = abs(self.w // 2)
            sp2.length2 = abs(self.h // 2)
            sp2.line.x_begin = self._control_pts['line2_start_coor'][0]
            sp2.line.y_begin = self._control_pts['line2_start_coor'][1]
            sp2.line.x_end = self._control_pts['line2_end_coor'][0]
            sp2.line.y_end = self._control_pts['line2_end_coor'][1]
            self._c_line2.set_shape_param(sp2)

            # set internal param
            rectangles = []
            for rect in self._c_line1.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.line1_rectangles = rectangles

            rectangles = []
            for rect in self._c_line2.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.line2_rectangles = rectangles

    def _update_fit(self, event=None):
        if event['name'] == 'set':
            # set _C object param
            fp = FitParam()
            fp.min_score = self.param.fit.min_score
            fp.distance_threshold = self.param.fit.distance_threshold
            fp.max_num_iterations = self.param.fit.max_num_iterations
            self._c_line1.set_fit_param(fp)
            self._c_line2.set_fit_param(fp)

            if self.in_show:
                # set interface param
                self._unconnect()
                self._w_min_score.value = self.param.fit.min_score
                self._w_distance_threshold.value = self.param.fit.distance_threshold
                self._w_max_num_iterations.value = self.param.fit.max_num_iterations
                self._connect()

        if event['name'] == 'value':
            # set param
            self._set = False
            self.param.fit.min_score = self._w_min_score.value
            self.param.fit.distance_threshold = self._w_distance_threshold.value
            self.param.fit.max_num_iterations = self._w_max_num_iterations.value
            self._set = True

            # set _C object param
            fp = FitParam()
            fp.min_score = self._w_min_score.value
            fp.distance_threshold = self._w_distance_threshold.value
            fp.max_num_iterations = self._w_max_num_iterations.value
            self._c_line1.set_fit_param(fp)
            self._c_line2.set_fit_param(fp)

            if self._show_result:
                self._run(None)

    def _update_edge(self, event=None):
        ep = self._c_class.EdgeParam()
        select_dict = {'all': ep.SelectAll, 'first': ep.SelectFirst, 'last': ep.SelectLast}
        transition_dict = {'all': ep.TransitionAll, 'positive': ep.TransitionPositive,
                           'negative': ep.TransitionNegative}
        interpolation_dict = {'nearest neighbor': ep.InterpolationNearestNeighbor,
                              'bicubic': ep.InterpolationBicubic, 'bilinear': ep.InterpolationBilinear}
        select_l = ['all', 'first', 'last']
        transition_l = ['all', 'positive', 'negative']
        interpolation_l = ['nearest neighbor', 'bicubic', 'bilinear']
        if event['name'] == 'set':
            # set _C object param
            ep = self._c_class.EdgeParam()
            ep.sigma = self.param.edge.sigma
            ep.threshold = self.param.edge.threshold
            ep.transition = transition_dict[self.param.edge.transition]
            ep.select = select_dict[self.param.edge.select]
            ep.interpolation = interpolation_dict[self.param.edge.interpolation]
            self._c_line1.set_edge_param(ep)
            self._c_line2.set_edge_param(ep)

            if self.in_show:
                # set interface param
                self._unconnect()
                self._w_sigma.value = self.param.edge.sigma
                self._w_threshold.value = self.param.edge.threshold
                self._w_transition.value = self.param.edge.transition
                self._w_select.value = self.param.edge.select
                self._w_interpolation.value = self.param.edge.interpolation
                self._w_transition.index = transition_l.index(self.param.edge.transition)
                self._w_select.index = select_l.index(self.param.edge.select)
                self._w_interpolation.index = interpolation_l.index(self.param.edge.interpolation)
                self._connect()

        if event['name'] in ['value', 'index']:
            # set param
            self._set = False
            self.param.edge.sigma = self._w_sigma.value
            self.param.edge.threshold = self._w_threshold.value
            self.param.edge.transition = transition_l[self._w_transition.index]
            self.param.edge.select = select_l[self._w_select.index]
            self.param.edge.interpolation = interpolation_l[self._w_interpolation.index]
            self._set = True

            # set _C object param
            ep = self._c_class.EdgeParam()
            ep.sigma = self._w_sigma.value
            ep.threshold = self._w_threshold.value
            ep.transition = transition_dict[self.param.edge.transition]
            ep.select = select_dict[self.param.edge.select]
            ep.interpolation = interpolation_dict[self.param.edge.interpolation]
            self._c_line1.set_edge_param(ep)
            self._c_line2.set_edge_param(ep)

            if self._show_result:
                self._run(None)

    def _update_control_pts(self, new_pt):
        super()._update_control_pts(new_pt, update_pt=False)
        if self._select_pt in ['line1_start_coor', 'line1_end_coor']:
            self._control_pts[self._select_pt] = new_pt
            x1, y1 = self._control_pts["line1_start_coor"]
            x2, y2 = self._control_pts["line1_end_coor"]
            self._output.value = f'line1_start:({int(x1)}, {int(y1)}) \n line1_end:({int(x2)}, {int(y2)})'
            self._update_shape({'name': 'value'})
            self._update_wh_coor()
        elif self._select_pt in ['line2_start_coor', 'line2_end_coor']:
            self._control_pts[self._select_pt] = new_pt
            x1, y1 = self._control_pts["line2_start_coor"]
            x2, y2 = self._control_pts["line2_end_coor"]
            self._output.value = f'line2_start:({int(x1)}, {int(y1)}) \n line2_end:({int(x2)}, {int(y2)})'
            self._update_shape({'name': 'value'})
            self._update_wh_coor()
        elif self._select_pt in ['line1_wh_coor', 'line2_wh_coor']:
            self._control_pts[self._select_pt] = new_pt
            self.w, self.h = self._calc_wh(new_pt, self._select_pt)
            self._output.value = f'length1:{self.w / 2:.2f} \n length2:{self.h / 2:.2f}'
            self._w_width.value = abs(int(self.w)) // 2
            self._w_height.value = abs(int(self.h)) // 2
            self._update_shape({'name': 'value'})
            if self._select_pt == 'line1_wh_coor':
                self._update_wh_coor(field='line2')
            else:
                self._update_wh_coor(field='line1')
        elif self._select_pt in ['line1', 'line2']:
            op = new_pt - self._origin_pt
            for key in self._control_pts.keys():
                if key.startswith(self._select_pt):
                    self._control_pts[key] = self._origin_cpt[key] + op
            self._update_shape({'name': 'value'})
            self._output.value = f'dx:{op[0].item():.2f}, dy:{op[1].item():.2f}'

    def update_widget(self):
        l1_start_coor = self._control_pts['line1_start_coor']
        l1_end_coor = self._control_pts['line1_end_coor']
        l2_start_coor = self._control_pts['line2_start_coor']
        l2_end_coor = self._control_pts['line2_end_coor']

        l1_center = (l1_start_coor + l1_end_coor) / 2
        l2_center = (l2_start_coor + l2_end_coor) / 2

        l1_arrow_begin_x = l1_center[0].item()
        l1_arrow_begin_y = l1_center[1].item()
        l1_arrow_v = l1_end_coor - l1_start_coor
        l1_arrow_v = l1_arrow_v / np.sqrt(np.sum((l1_arrow_v * l1_arrow_v))) * 15
        l1_arrow_vx = l1_arrow_v[0].item()
        l1_arrow_vy = l1_arrow_v[1].item()
        l1_arrow_vx2 = -l1_arrow_vy
        l1_arrow_vy2 = l1_arrow_vx

        l2_arrow_begin_x = l2_center[0].item()
        l2_arrow_begin_y = l2_center[1].item()
        l2_arrow_v = l2_end_coor - l2_start_coor
        l2_arrow_v = l2_arrow_v / np.sqrt(np.sum((l2_arrow_v * l2_arrow_v))) * 15
        l2_arrow_vx = l2_arrow_v[0].item()
        l2_arrow_vy = l2_arrow_v[1].item()
        l2_arrow_vx2 = -l2_arrow_vy
        l2_arrow_vy2 = l2_arrow_vx

        parts = {}
        edge_point_list = []

        if not self._hide:
            # draw control pt
            for index, key in enumerate(self._control_pts.keys()):
                control_pt = self._control_pts[key]
                x, y = control_pt
                parts[f'control{index}'] = dict(type='circle', x=x, y=y, r=2.5, line_width=1,
                                                line_color='#006dff', fill_color='#006dff', fill=True)

            # draw rectangles
            for index, rect in enumerate(self.line1_rectangles):
                x, y, w, h, t = rect
                parts[f'line1_rectangle{index}'] = dict(type='rectangle', x=x, y=y, w=w, h=h, t=t,
                                                        line_width=2, line_color='#006dff', fill=False)

            for index, rect in enumerate(self.line2_rectangles):
                x, y, w, h, t = rect
                parts[f'line2_rectangle{index}'] = dict(type='rectangle', x=x, y=y, w=w, h=h, t=t,
                                                        line_width=2, line_color='#006dff', fill=False)

            # draw line
            parts['line1'] = dict(type='line', begin_x=l1_start_coor[0], end_x=l1_end_coor[0],
                                  begin_y=l1_start_coor[1], end_y=l1_end_coor[1], line_style='-',
                                  line_width=1, line_color='gold')

            parts['line2'] = dict(type='line', begin_x=l2_start_coor[0], end_x=l2_end_coor[0],
                                  begin_y=l2_start_coor[1], end_y=l2_end_coor[1], line_style='-',
                                  line_width=1, line_color='gold')

            # draw arrow
            parts['line1_arrow1'] = dict(type='arrow', x=l1_arrow_begin_x, y=l1_arrow_begin_y, vx=l1_arrow_vx,
                                         vy=l1_arrow_vy,
                                         line_width=10, line_color='#ff00ba', fill_color='#ff00ba', fill=False, order=4)
            parts['line1_arrow2'] = dict(type='arrow', x=l1_arrow_begin_x, y=l1_arrow_begin_y, vx=l1_arrow_vx2,
                                         vy=l1_arrow_vy2,
                                         line_width=10, line_color='#ff00ba', fill_color='#ff00ba', fill=False, order=4)

            parts['line2_arrow1'] = dict(type='arrow', x=l2_arrow_begin_x, y=l2_arrow_begin_y, vx=l2_arrow_vx,
                                         vy=l2_arrow_vy,
                                         line_width=10, line_color='#ff00ba', fill_color='#ff00ba', fill=False, order=4)
            parts['line2_arrow2'] = dict(type='arrow', x=l2_arrow_begin_x, y=l2_arrow_begin_y, vx=l2_arrow_vx2,
                                         vy=l2_arrow_vy2,
                                         line_width=10, line_color='#ff00ba', fill_color='#ff00ba', fill=False, order=4)

        if self._show_result:
            img_w, img_h = self.img_w, self.img_h
            if self._l1_result.find:
                pt1_list = []
                x1 = self._l1_result.line.x_begin
                x2 = self._l1_result.line.x_end
                y1 = self._l1_result.line.y_begin
                y2 = self._l1_result.line.y_end
                l1_arrow_v = [x2 - x1, y2 - y1]
                l1_center = [x1 / 2 + x2 / 2, y1 / 2 + y2 / 2]
                if abs(l1_arrow_v[0]) < 1:
                    x1, y1 = l1_center[0], l1_center[1]
                    dx1, dy1 = l1_arrow_v[0], l1_arrow_v[1]
                    top = (x1 - y1 / dy1 * dx1, 0)
                    bottom = (x1 + (img_h - y1) / dy1 * dx1, img_h)
                    pt1_list = [top, bottom]
                elif abs(l1_arrow_v[1]) < 1:
                    x1, y1 = l1_center[0], l1_center[1]
                    dx1, dy1 = l1_arrow_v[0], l1_arrow_v[1]
                    left = (0, y1 - x1 / dx1 * dy1)
                    right = (img_w, y1 + (img_w - x1) / dx1 * dy1)
                    pt1_list = [left, right]
                else:
                    x1, y1 = l1_center[0], l1_center[1]
                    dx1, dy1 = l1_arrow_v[0], l1_arrow_v[1]
                    top = (x1 - y1 / dy1 * dx1, 0)
                    bottom = (x1 + (img_h - y1) / dy1 * dx1, img_h)
                    left = (0, y1 - x1 / dx1 * dy1)
                    right = (img_w, y1 + (img_w - x1) / dx1 * dy1)
                    for pt in [top, bottom, left, right]:
                        if pt[0] >= 0 and pt[1] >= 0 and pt[0] <= img_w and pt[1] <= img_h:
                            pt1_list.append(pt)
                parts['line1_result'] = dict(type='line', begin_x=pt1_list[0][0], end_x=pt1_list[1][0],
                                             begin_y=pt1_list[0][1], end_y=pt1_list[1][1], line_style='--',
                                             line_width=2, line_color='#11bb55')
                for index, edge_point in enumerate(self._l1_result.edges):
                    if edge_point.used:
                        color = '#59ff00'
                    else:
                        color = '#ff4400'
                    parts[f'edge1_{index}'] = dict(type='cross', x=edge_point.x, y=edge_point.y,
                                                   r=3, line_color=color, line_width=1)

            if self._l2_result.find:
                pt2_list = []
                x3 = self._l2_result.line.x_begin
                x4 = self._l2_result.line.x_end
                y3 = self._l2_result.line.y_begin
                y4 = self._l2_result.line.y_end
                l2_arrow_v = [x4 - x3, y4 - y3]
                l2_center = [x3 / 2 + x4 / 2, y3 / 2 + y4 / 2]
                if abs(l2_arrow_v[0]) < 1:
                    x2, y2 = l2_center[0], l2_center[1]
                    dx2, dy2 = l2_arrow_v[0], l2_arrow_v[1]
                    top = (x2 - y2 / dy2 * dx2, 0)
                    bottom = (x2 + (img_h - y2) / dy2 * dx2, img_h)
                    pt2_list = [top, bottom]
                elif abs(l2_arrow_v[1]) < 1:
                    x2, y2 = l2_center[0], l2_center[1]
                    dx2, dy2 = l2_arrow_v[0], l2_arrow_v[1]
                    left = (0, y2 - x2 / dx2 * dy2)
                    right = (img_w, y2 + (img_w - x2) / dx2 * dy2)
                    pt2_list = [left, right]
                else:
                    x2, y2 = l2_center[0], l2_center[1]
                    dx2, dy2 = l2_arrow_v[0], l2_arrow_v[1]
                    top = (x2 - y2 / dy2 * dx2, 0)
                    bottom = (x2 + (img_h - y2) / dy2 * dx2, img_h)
                    left = (0, y2 - x2 / dx2 * dy2)
                    right = (img_w, y2 + (img_w - x2) / dx2 * dy2)
                    for pt in [top, bottom, left, right]:
                        if pt[0] >= 0 and pt[1] >= 0 and pt[0] <= img_w and pt[1] <= img_h:
                            pt2_list.append(pt)
                parts['line2_result'] = dict(type='line', begin_x=pt2_list[0][0], end_x=pt2_list[1][0],
                                             begin_y=pt2_list[0][1], end_y=pt2_list[1][1], line_style='--',
                                             line_width=2, line_color='#11bb55')
                for index, edge_point in enumerate(self._l2_result.edges):
                    if edge_point.used:
                        color = '#59ff00'
                    else:
                        color = '#ff4400'
                    parts[f'edge2_{index}'] = dict(type='cross', x=edge_point.x, y=edge_point.y,
                                                   r=3, line_color=color, line_width=1)

            cx, cy = self.result.x, self.result.y
            if self.result.find and cx > 0 and cy > 0 and cx <= img_w and cy <= img_h:
                parts['intersection'] = dict(type='circle', x=cx, y=cy, r=2.5, line_width=1, order=5,
                                             line_color='#ff6d00', fill_color='#ff6d00', fill=True)
        self._update_fig(parts)

    def _get_result(self, line1_c_result, line2_c_result):
        result = copy.deepcopy(self.result)
        result.find = line1_c_result.find and line2_c_result.find
        result.score = min(line1_c_result.score, line2_c_result.score)
        if not result.find:
            return result

        x1 = line1_c_result.line.x_begin
        x2 = line1_c_result.line.x_end
        y1 = line1_c_result.line.y_begin
        y2 = line1_c_result.line.y_end

        x3 = line2_c_result.line.x_begin
        x4 = line2_c_result.line.x_end
        y3 = line2_c_result.line.y_begin
        y4 = line2_c_result.line.y_end

        l1_t = math.atan2(-y2 + y1, x2 - x1) * 180 / math.pi
        l2_t = math.atan2(-y4 + y3, x4 - x3) * 180 / math.pi

        divx = ((x3 - x4) * (y1 - y2) - (x1 - x2) * (y3 - y4))
        divy = ((y3 - y4) * (x1 - x2) - (y1 - y2) * (x3 - x4))
        if divx == 0 or divy == 0:
            result.find = False
            x0 = 0
            y0 = 0
        else:
            x0 = ((x3 - x4) * (x2 * y1 - x1 * y2) - (x1 - x2) * (x4 * y3 - x3 * y4)) / divx
            y0 = ((y3 - y4) * (y2 * x1 - y1 * x2) - (y1 - y2) * (y4 * x3 - y3 * x4)) / divy
        result.x = x0
        result.y = y0
        result.line1_t = l1_t
        result.line2_t = l2_t
        if self.param.shape.template_line1_angle is not None:
            length1 = self._get_d(np.array([x1, y1]), np.array([x2, y2]))
            length2 = self._get_d(np.array([x3, y3]), np.array([x4, y4]))
            if length1 > length2:
                result.offset[2] = l1_t - self.param.shape.template_line1_angle
            else:
                result.offset[2] = l2_t - self.param.shape.template_line2_angle
            xs, ys, ts = self.param.shape.template_x, self.param.shape.template_y, result.offset[2]
            ts = ts / 180 * math.pi
            new_x = xs * math.cos(ts) + ys * math.sin(ts)
            new_y = ys * math.cos(ts) - xs * math.sin(ts)
            result.offset[0] = x0 - new_x
            result.offset[1] = y0 - new_y
        return result

    def run(self, img_path, offset=None):
        self._show_result = False

        if type(img_path) is str:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        elif type(img_path).__name__ == 'PosixPath':
            self.img_path = str(img_path)
            self.img = cv2.imread(self.img_path, cv2.IMREAD_GRAYSCALE)
            self.img_w = self.img.shape[1]
            self.img_h = self.img.shape[0]
        else:
            img = img_path
            if len(img.shape) != 2:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img_path = None

        if self.offset is not None:
            self.param._load_json(self._get_save_param()._get_json())
            self.offset = None
        if offset is not None:
            self.offset = offset
            self._transform_by_offset()

        self._update_shape({'name': 'set'})
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})
        c_result_1 = self._c_line1.run(img)
        c_result_2 = self._c_line2.run(img)
        result = self._get_result(c_result_1, c_result_2)
        self.result = result
        if not result.find:
            return None
        else:
            return result.offset

    def _run(self, event):
        self._update_shape({'name': 'set'})
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})
        self._show_result = True
        self._l1_result = self._c_line1.run(self.img)
        self._l2_result = self._c_line2.run(self.img)
        self.result = self._get_result(self._l1_result, self._l2_result)

        if self.in_show:
            score = min(self._l1_result.score, self._l2_result.score)
            if self.result.find:
                if self.param.shape.template_x is not None:
                    self._output.value = f'Find counter! result:\n{self.result} \noffset:{self.offset}'
                else:
                    self._output.value = f'Find counter but not set template! result: \n{self.result}\noffset:{self.offset}'
            else:
                self._output.value = f'Not find any Counter! please try angin \n current scores:{score:.2f}\noffset:{self.offset}'
            self.update_widget()

    def _get_save_param(self):
        if self.offset is None:
            return self.param
        else:
            offset = self.offset
            new_param = PyCounterParam(None)
            new_param._load_json(copy.deepcopy(self.param._get_json()))
            new_param.shape._init = True
            pt1 = (new_param.shape.line1_x_begin, new_param.shape.line1_y_begin)
            pt2 = (new_param.shape.line1_x_end, new_param.shape.line1_y_end)
            pt3 = (new_param.shape.line2_x_begin, new_param.shape.line2_y_begin)
            pt4 = (new_param.shape.line2_x_end, new_param.shape.line2_y_end)
            pt1 = self._reverse_offset_pt(pt1, offset)
            pt2 = self._reverse_offset_pt(pt2, offset)
            pt3 = self._reverse_offset_pt(pt3, offset)
            pt4 = self._reverse_offset_pt(pt4, offset)
            new_param.shape.line1_x_begin, new_param.shape.line1_y_begin = pt1
            new_param.shape.line1_x_end, new_param.shape.line1_y_end = pt2
            new_param.shape.line2_x_begin, new_param.shape.line2_y_begin = pt3
            new_param.shape.line2_x_end, new_param.shape.line2_y_end = pt4
            if new_param.shape.template_line1_angle is not None:
                pt5 = (new_param.shape.template_x, new_param.shape.template_y)
                pt5 = self._reverse_offset_pt(pt5, offset)
                new_param.shape.template_x, new_param.shape.template_y = pt5
                new_param.shape.template_line1_angle -= offset[2]
                new_param.shape.template_line2_angle -= offset[2]
            return new_param

    def _transform_by_offset(self):
        offset = self.offset
        if offset is not None:
            self.param.shape._init = True
            pt1 = (self.param.shape.line1_x_begin, self.param.shape.line1_y_begin)
            pt2 = (self.param.shape.line1_x_end, self.param.shape.line1_y_end)
            pt3 = (self.param.shape.line2_x_begin, self.param.shape.line2_y_begin)
            pt4 = (self.param.shape.line2_x_end, self.param.shape.line2_y_end)
            pt1 = self._offset_pt(pt1, offset)
            pt2 = self._offset_pt(pt2, offset)
            pt3 = self._offset_pt(pt3, offset)
            pt4 = self._offset_pt(pt4, offset)
            self.param.shape.line1_x_begin, self.param.shape.line1_y_begin = pt1
            self.param.shape.line1_x_end, self.param.shape.line1_y_end = pt2
            self.param.shape.line2_x_begin, self.param.shape.line2_y_begin = pt3
            self.param.shape.line2_x_end, self.param.shape.line2_y_end = pt4
            if self.param.shape.template_line1_angle is not None:
                pt5 = (self.param.shape.template_x, self.param.shape.template_y)
                pt5 = self._offset_pt(pt5, offset)
                self.param.shape.template_x, self.param.shape.template_y = pt5
                self.param.shape.template_line1_angle += offset[2]
                self.param.shape.template_line2_angle += offset[2]
            self.param.shape._init = False

    def set_template(self, event):
        if self.result.find:
            self.param.shape._init = True
            self.param.shape.template_x = self.result.x
            self.param.shape.template_y = self.result.y
            self.param.shape.template_line1_angle = self.result.line1_t
            self.param.shape.template_line2_angle = self.result.line2_t
            self.param.shape._init = False
            self._output.value = f'Setting the template successfully'
        else:
            self._output.value = f'Sorry, Not find any counter'

    def init_param(self):
        self.param.shape._init = True
        self.param.shape.line1_x_begin = self.img_w * 0.2
        self.param.shape.line1_y_begin = self.img_h * 0.2
        self.param.shape.line1_x_end = self.img_w * 0.6
        self.param.shape.line1_y_end = self.img_h * 0.2

        self.param.shape.line2_x_begin = self.img_w * 0.7
        self.param.shape.line2_y_begin = self.img_h * 0.3
        self.param.shape.line2_x_end = self.img_w * 0.7
        self.param.shape.line2_y_end = self.img_h * 0.7
        self.param.shape._init = False
        self.if_param_init = True

    def show(self, img, offset=None):
        super().show(img)
        self._w_transition.value = 'all'
        if not self.if_param_init:
            self.init_param()
        if self.offset is not None:
            self.param._load_json(self._get_save_param()._get_json())
            self.offset = None
        if offset is not None:
            if type(offset) is list:
                self.offset = offset
                self._transform_by_offset()
            else:
                self.offset_func = offset
                self.offset = self.offset_func(self.img)
                self._transform_by_offset()

        self._update_shape({'name': 'set'})
        self._update_edge({'name': 'set'})
        self._update_fit({'name': 'set'})
        box_layout = widgets.Layout(display='flex',
                                    flex_flow='column',
                                    align_items='flex-end',
                                    width='30%')

        box_layout1 = widgets.Layout(display='flex',
                                     flex_flow='column',
                                     align_items='flex-end',
                                     width='20%')

        self._w_set_template = widgets.Button(
            description='Set template',
            button_style='',
            layout=Layout(height='auto', width='140px')
        )
        self._w_set_template.on_click(self.set_template)

        w_edge = VBox([widgets.Label('Edge param:'), self._w_sigma, self._w_threshold,
                       self._w_select, self._w_transition, self._w_interpolation], layout=box_layout1)

        w_fit = VBox([widgets.Label('Fit param:'), self._w_min_score, self._w_distance_threshold,
                      self._w_max_num_iterations, self._w_hide], layout=box_layout1)

        w_calc_result = VBox([self._w_run, self._output], layout=box_layout)
        w_fig = interactive(self._update, name=widgets.Label('Shape param:'),
                            width=self._w_width, height=self._w_height, num_measure=self._w_num)

        if self.dataset is None:
            w_out = HBox([VBox([w_fig, self._w_set_template]), w_edge, w_fit, w_calc_result])
        else:
            w_show = HBox([self._w_backup, self._w_play, self._w_forward, self._w_img_slider])
            w_out = VBox([w_show, HBox([VBox([w_fig, self._w_set_template]), w_edge, w_fit, w_calc_result])])
        return w_out
