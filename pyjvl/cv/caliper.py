'''
Copyright (C) 2022 JABIL

'''

from matplotlib.backend_bases import MouseButton
from ipywidgets import Output, HBox, VBox, widgets, interactive, interact, Layout
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import numpy as np
import cv2
import math
import time
import copy
from pyjvl._C.libjvl import *
from .utils.caliper_ui import *
from .utils.caliper_param import *


__all__ = ['FindPointTool', 'FindLineTool', 'FindCircleTool']

class FindPointTool(CaliperUI):
    def __init__(self, figsize=(9, 5), adsorb_pixed=10):
        super().__init__(figsize=figsize, adsorb_pixed=adsorb_pixed)
        self.param = PyPointParam(self)
        self.result = PyPointResult()
        self._c = FindPoint()
        self._c_class = FindPoint
        self.if_param_init = False

    def _update_wh_coor(self):
        t = self.angle / 180 * math.pi
        w, h = self.w, self.h
        x, y = self._control_pts['center_coor'][0].item(), self._control_pts['center_coor'][1].item()
        dx = (w*math.cos(t) + h*math.sin(t))/2
        dy = (w*math.sin(t) - h*math.cos(t))/2
        new_x = dx + x
        new_y = dy + y
        self._control_pts['wh_coor'] = np.array((new_x, new_y))

    def _update_rotate_coor(self):
        t = self.angle / 180 * math.pi
        w, h = self.w, self.h
        x, y = self._control_pts['center_coor'][0].item(), self._control_pts['center_coor'][1].item()
        dx = h*math.sin(t)/2
        dy = -h*math.cos(t)/2
        new_x = dx + x
        new_y = dy + y
        self._control_pts['rotate_coor'] = np.array((new_x, new_y))

    def _clac_wh(self, new_pt):
        x, y = self._control_pts['center_coor'][0].item(), self._control_pts['center_coor'][1].item()
        a, b = new_pt[0].item() - x, new_pt[1].item() - y
        t = self.angle / 180 * math.pi
        w = abs(a*math.cos(t) + b*math.sin(t))*2
        h = abs(a*math.sin(t) - b*math.cos(t))*2
        return w, h

    def _clac_t(self, new_pt):
        v = self._control_pts['center_coor'] - new_pt
        t = math.atan2(v[1].item(), v[0].item())*180/math.pi
        t = t - 90
        return t

    def _update_shape(self, event=None):
        '''
        event['name'] = 'set': Modify internal and interface properties from param properties
        event['name'] = 'value': Modify internal and param properties from internal properties
        '''
        if event['name'] == 'set':
            x, y = self.param.shape.x, self.param.shape.y
            w, h = abs(self.param.shape.length1) * 2, abs(self.param.shape.length2) * 2
            t = self.param.shape.angle

            # set _C object param
            sp = RotRect(x, y, w, h, t)
            self._c.set_shape_param(sp)

            # set internal param
            self.w = w
            self.h = h
            self.angle = t / math.pi * 180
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

        if event['name'] == 'value':
            # set param
            self._set = False
            self.param.shape.length1 = abs(self.w // 2)
            self.param.shape.length2 = abs(self.h // 2)
            self.param.shape.x = self._control_pts['center_coor'][0].item()
            self.param.shape.y = self._control_pts['center_coor'][1].item()
            self.param.shape.angle = self.angle / 180 * math.pi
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
            self._update_shape({'name':'value'})
            x, y = self._control_pts['center_coor'][0].item(), self._control_pts['center_coor'][1].item()
            self._output.value = f"center:{x:.2f}, {y:.2f}"
        elif self._select_pt == 'wh_coor':
            self._control_pts['wh_coor'] = new_pt
            self.w, self.h = self._clac_wh(new_pt)
            self._w_width.value = abs(int(self.w)) // 2
            self._w_height.value = abs(int(self.h)) // 2
            self._update_rotate_coor()
            self._update_shape({'name':'value'})
            self._output.value = f'width:{self.w:.2f}, height:{self.h:.2f}'
        elif self._select_pt == 'rotate_coor':
            t = self._clac_t(new_pt)
            self.angle = t
            self._update_wh_coor()
            self._update_rotate_coor()
            self._update_shape({'name':'value'})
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
            if len(self._result.edges)!=0:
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
        if not self.if_param_init:
            self.init_param()

        self._update_shape({'name':'set'})
        self._update_edge({'name':'set'})

        self._show_result = True
        self._result = self._c.run(self.img)
        self.result = self._get_result(self._result)
        if len(self._result.edges)!=0:
            x = self._result.edges[0].x
            y = self._result.edges[0].y
            self._output.value = f'Find point! \n point: ({x:.2f},{y:.2f})'
        else:
            self._output.value = f'Not find any point! please try angin'
        self.update_widget()

    def _update(self, name, width, height):
        if self._select_pt is None:
            self.w = width * 2
            self.h = height * 2
            self._update_shape({'name':'value'})
            self._update_wh_coor()
            self._update_rotate_coor()
            if self._show_result:
                self._run(None)
            else:
                self.update_widget()
    
    def init_param(self):
        self.param.shape._init = True
        self.param.shape.x = self.img_w//2
        self.param.shape.y = self.img_h//2
        self.param.shape.angle = 0
        self.param.shape._init = False
        self.if_param_init = True

    def show(self, img):
        super().show(img)
        if not self.if_param_init:
            self.init_param()

        self._update_shape({'name':'set'})
        self._update_edge({'name':'set'})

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
        w_out = HBox([VBox([w_fig, self._w_hide]), w_edge, w_calc_result])
        return w_out


class FindLineTool(CaliperUI):
    def __init__(self, figsize=(9, 5), adsorb_pixed=10):
        super().__init__(figsize=figsize, adsorb_pixed=adsorb_pixed)
        self.param = PyLineParam(self)
        self.result = PyLineResult()
        self._c = FindLine()
        self._c_class = FindLine
        self.if_param_init = False

    def _update_shape(self, event=None):
        if event['name'] == 'set':
            # set _C object param
            sp = FindLine.ShapeParam()
            sp.num_measures = self.param.shape.num_measure
            sp.length1 = abs(self.param.shape.length1)
            sp.length2 = abs(self.param.shape.length2)
            sp.line.x_begin = self.param.shape.x_begin
            sp.line.y_begin = self.param.shape.y_begin
            sp.line.x_end = self.param.shape.x_end
            sp.line.y_end = self.param.shape.y_end
            self._c.set_shape_param(sp)

            # set internal param
            rectangles = []
            for rect in self._c.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.rectangles = rectangles
            self.w = abs(self.param.shape.length1) * 2
            self.h = abs(self.param.shape.length2) * 2
            self.num_measure = self.param.shape.num_measure
            control_pts = {'start_coor': (self.param.shape.x_begin, self.param.shape.y_begin),
                       'end_coor': (self.param.shape.x_end, self.param.shape.y_end), 'wh_coor': (0, 0)}
            self._set_control_pts(control_pts)
            self._update_wh_coor()


            # set interface param
            self._unconnect()
            self._w_width.value = abs(self.param.shape.length1)
            self._w_height.value = abs(self.param.shape.length2)
            self._connect()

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
        super()._update_control_pts(new_pt)
        if self._select_pt in ['start_coor', 'end_coor']:
            x1, y1 = self._control_pts["start_coor"]
            x2, y2 = self._control_pts["end_coor"]
            self._output.value = f'start:({int(x1)}, {int(y1)}) \n end:({int(x2)}, {int(y2)})'
            self._update_shape({'name':'value'})
            self._update_wh_coor()
        elif self._select_pt == 'wh_coor':
            self._output.value = f'length1:{self.w/2:.2f} \n length2:{self.h/2:.2f}'
            self.w, self.h = self._clac_wh(new_pt)
            self._w_width.value = abs(int(self.w)) // 2
            self._w_height.value = abs(int(self.h)) // 2
            self._update_shape({'name':'value'})

    def update_widget(self):
        start_coor = self._control_pts['start_coor']
        end_coor = self._control_pts['end_coor']
        center = (start_coor + end_coor) / 2
        arrow_begin_x = center[0].item()
        arrow_begin_y = center[1].item()
        arrow_v = end_coor - start_coor
        arrow_v = arrow_v/np.sqrt(np.sum((arrow_v*arrow_v))) * 15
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
                parts['line_result'] = dict(type='line', begin_x=self._result.line.x_begin, end_x=self._result.line.x_end, 
                     begin_y=self._result.line.y_begin, end_y=self._result.line.y_end, line_style='--',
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
        if not self.if_param_init:
            self.init_param()

        self._update_shape({'name':'set'})
        self._update_edge({'name':'set'})
        self._update_fit({'name':'set'})

        self._show_result = True
        self._result = self._c.run(self.img)
        self.result = self._get_result(self._result)

        score = self._result.score
        if self._result.find:
            x1 = self._result.line.x_begin
            y1 = self._result.line.y_begin
            x2 = self._result.line.x_end
            y2 = self._result.line.y_end
            length = self._get_d(np.array([x1, y1]), np.array([x2, y2]))
            self._output.value = f'Find line! \n Begin coord: ({x1:.2f},{y1:.2f}) \n End coord:({x2:.2f},{y2:.2f}) \n length:{length:.2f} \n Score:{score:.2f}'
        else:
            self._output.value = f'Not find any line! please try angin \n current scores:{score:.2f}'
        self.update_widget()

    def _update(self, name, width, height, num_measure):
        if self._select_pt is None:
            self.w = width * 2
            self.h = height * 2
            self.num_measure = num_measure
            self._update_shape({'name':'value'})
            self._update_wh_coor()
            if self._show_result:
                self._run(None)
            else:
                self.update_widget()

    def init_param(self):
        self.param.shape._init = True
        self.param.shape.x_begin = self.img_w*0.2
        self.param.shape.y_begin = self.img_h//2
        self.param.shape.x_end = self.img_w*0.8
        self.param.shape.y_end = self.img_h//2
        self.param.shape._init = False
        self.if_param_init = True

    def show(self, img):
        super().show(img)
        if not self.if_param_init:
            self.init_param()

        self._update_shape({'name':'set'})
        self._update_edge({'name':'set'})
        self._update_fit({'name':'set'})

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
        w_out = HBox([w_fig, w_edge, w_fit, w_calc_result])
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

    def _clac_circle(self):
        p1 = self._control_pts['start_coor']
        p2 = self._control_pts['middle_coor']
        p3 = self._control_pts['end_coor']
            # 特殊情况，起始终止接近
        if self._select_mode == 'Two_Points':
            center = (p3+p2)/2
            cx, cy = center
            r = (np.linalg.norm(p3-p2))/2
        else:
            x, y, z = p1[0]+p1[1]*1j, p2[0]+p2[1]*1j, p3[0]+p3[1]*1j
            w = (z-x)/(y-x)
            c = (x-y)*(w-abs(w)**2)/2j/w.imag-x
            cx, cy, r = round(-c.real,5),round(-c.imag, 5), abs(c+x)
        
        if self._select_mode == 'Two_Points':
            start_t = math.atan2(p1[1] - cy, p1[0] - cx)*180/math.pi
            end_t = start_t + 0.01
        elif self._vd>0:
            start_t = math.atan2(p1[1] - cy, p1[0] - cx)*180/math.pi
            end_t = math.atan2(p3[1] - cy, p3[0] - cx)*180/math.pi
        else:
            start_t = math.atan2(p3[1] - cy, p3[0] - cx)*180/math.pi
            end_t = math.atan2(p1[1] - cy, p1[0] - cx)*180/math.pi
        self.cx = float(cx)
        self.cy = float(cy)
        self.r = float(r)
        self.start_t = -float(start_t)
        self.end_t = -float(end_t)

    def _get_vd(self, new_pt):
        p1, p2 = self._control_pts['start_coor'], self._control_pts['end_coor']
        p3 = new_pt
        if self._select_mode == 'Two_Points':
            self._vd = np.linalg.norm(p3-p2)
        else:
            v_ab = p3 - p1
            v_ac = p2 - p1
            vd = np.cross(v_ab, v_ac) / np.linalg.norm(v_ac)
            if abs(vd)<=1e-3:
                if vd<0:
                    self._vd = 0.001
                else:
                    self._vd = -0.001
            else:
                self._vd = -vd.item()

    def _update_middle(self):
        p1, p2 = self._control_pts['start_coor'], self._control_pts['end_coor']
        v_ab = p2-p1
        center = (p1+p2)/2
        rv_ab = v_ab[::-1] * np.array([1,-1])
        v = rv_ab*self._vd/np.linalg.norm(v_ab)
        self._control_pts['middle_coor'] = center - v

    def _recalc_control_pts(self):
        vx1, vy1 = self.r * math.cos(-self.start_t/180*math.pi) + self.cx, self.r * math.sin(-self.start_t/180*math.pi) + self.cy
        vx2, vy2 = self.r * math.cos(-self.end_t/180*math.pi) + self.cx, self.r * math.sin(-self.end_t/180*math.pi) + self.cy
        mid_t = (self.start_t+self.end_t)/2
        vx3, vy3 = self.r * math.cos(-mid_t/180*math.pi) + self.cx, self.r * math.sin(-mid_t/180*math.pi) + self.cy
        self._control_pts['start_coor'] = np.array([vx1, vy1])
        self._control_pts['end_coor'] = np.array([vx2, vy2])
        self._control_pts['middle_coor'] = np.array([vx3, vy3])
        self._get_vd(self._control_pts['middle_coor'])
        self._update_wh_coor()

    def _update_shape(self, event=None):
        if event['name'] == 'set':
            # set _C object param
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

            # set internal param
            rectangles = []
            for rect in self._c.regions:
                rectangles.append([rect.x, rect.y, rect.w, rect.h, rect.r])
            self.rectangles = rectangles
            self.w = abs(self.param.shape.length1) * 2
            self.h = abs(self.param.shape.length2) * 2
            self.num_measure = self.param.shape.num_measure
            self.start_t = self.param.shape.start_t
            self.end_t = self.param.shape.end_t
            if self.end_t <= self.start_t:
                self.end_t += 360
            self.cx = self.param.shape.x
            self.cy = self.param.shape.y
            self.r = self.param.shape.radius
            control_pts = {'start_coor': (0, 0), 'end_coor': (0, 0), 'middle_coor': (0, 0), 'wh_coor':(0, 0)}
            self._set_control_pts(control_pts)
            self._recalc_control_pts()

            # set interface param
            self._unconnect()
            self._w_width.value = self.param.shape.length1
            self._w_height.value = self.param.shape.length2
            self._w_num.value = self.num_measure
            self._connect()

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
            if st<0:
                st += 360
            if et <0:
                et += 360
            if et<st:
                et += 360
            ct = -math.atan2(cur_pt[1] - self.cy, cur_pt[0] - self.cx)*180/math.pi
            if ct<0:
                ct += 360
            if ct<st:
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
            if d<=5:
                self._select_mode = 'Two_Points'
                self._control_pts['start_coor'] = self._control_pts['end_coor']
            else:
                self._select_mode = 'Three_Points'
                self._control_pts[self._select_pt] = new_pt
                self._update_middle()
            xs, ys = self._control_pts['start_coor']
            self._output.value = f'start:({xs.item():.2f},{ys.item():.2f})'
            self._clac_circle()
            self._update_shape({'name':'value'})
            self._update_wh_coor()
        elif self._select_pt == 'end_coor':
            d = self._get_d(self._control_pts['start_coor'], new_pt)
            if d<=5:
                self._select_mode = 'Two_Points'
                self._control_pts['end_coor'] = self._control_pts['start_coor']
            else:
                self._select_mode = 'Three_Points'
                self._control_pts[self._select_pt] = new_pt
                self._update_middle()
            xs, ys = self._control_pts['end_coor']
            self._output.value = f'end:({xs.item():.2f},{ys.item():.2f})'
            self._clac_circle()
            self._update_shape({'name':'value'})
            self._update_wh_coor()
        elif self._select_pt == 'middle_coor':
            if self._select_mode == 'Two_Points':
                self._control_pts['middle_coor'] = new_pt
                self._get_vd(new_pt)
            else:
                self._get_vd(new_pt)
                self._update_middle()
            self._clac_circle()
            self._update_shape({'name':'value'})
            self._update_wh_coor()
            xs, ys = self._control_pts['middle_coor']
            self._output.value = f'middle:({xs.item():.2f},{ys.item():.2f})'
        elif self._select_pt == 'wh_coor':
            self._control_pts['wh_coor'] = new_pt
            self.w, self.h = self._clac_wh(new_pt)
            self._w_width.value = abs(int(self.w)) // 2
            self._w_height.value = abs(int(self.h)) // 2
            self._update_shape({'name':'value'})
            self._output.value = f'length1:{self.w/2:.2f}, length2:{self.h/2:.2f}'
        elif self._select_pt =='arc':
            op = new_pt - self._origin_pt
            for key in self._control_pts.keys():
                self._control_pts[key] = self._origin_cpt[key] + op
            self._clac_circle()
            self._update_shape({'name':'value'})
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
        if not self.if_param_init:
            self.init_param()

        self._update_shape({'name':'set'})
        self._update_edge({'name':'set'})
        self._update_fit({'name':'set'})

        self._show_result = True
        self._result = self._c.run(self.img)
        self.result = self._get_result(self._result)

        score = self._result.score
        if self._result.find:
            cx = self._result.circle.x
            cy = self._result.circle.y
            r = self._result.circle.radius
            self._output.value = f'Find circle! \n Center: ({cx:.2f},{cy:.2f}) \n Radius:({r:.2f}) \n Score:{score:.2f}'
        else:
            self._output.value = f'Not find any line! please try angin \n current scores:{score:.2f}'
        self.update_widget()

    def _update(self, name, width, height, num_measure):
        if self._select_pt is None:
            self.w = width * 2
            self.h = height * 2
            self.num_measure = num_measure
            self._update_shape({'name':'value'})
            if self._show_result:
                self._run(None)
            else:
                self.update_widget()
    
    def init_param(self):
        self.param.shape._init = True
        self.param.shape.x = self.img_w//2
        self.param.shape.y = self.img_h//2
        self.param.shape.radius = self.img_w * 0.3
        self.param.shape.start_t = 0
        self.param.shape.end_t = 180
        self.param.shape._init = False
        self.if_param_init = True

    def show(self, img):
        super().show(img)

        if not self.if_param_init:
            self.init_param()

        self._update_shape({'name':'set'})
        self._update_edge({'name':'set'})
        self._update_fit({'name':'set'})

        self._w_num.min = 4
        box_layout = widgets.Layout(display='flex',
                flex_flow='column',
                align_items='flex-end',
                width='30%')

        box_layout1 = widgets.Layout(display='flex',
                flex_flow='column',
                align_items='flex-end',
                width='20%')

        w_edge = VBox([widgets.Label('Edge param:'), self._w_sigma, self._w_threshold, 
                       self._w_select, self._w_transition, self._w_interpolation],layout=box_layout1)

        w_fit = VBox([widgets.Label('Fit param:'), self._w_min_score, self._w_distance_threshold, 
                      self._w_max_num_iterations, self._w_hide], layout=box_layout1)

        w_calc_result = VBox([self._w_run, self._output], layout=box_layout)
        w_fig = interactive(self._update, name=widgets.Label('Shape param:'), 
                            width=self._w_width, height=self._w_height, num_measure=self._w_num)
        w_out = HBox([w_fig, w_edge, w_fit, w_calc_result])
        return w_out
