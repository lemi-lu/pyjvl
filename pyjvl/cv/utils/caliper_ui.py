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
import time
import math
import json
from .caliper_param import *
from pyjvl._C.libjvl import *
import copy
import threading


__all__ = ['InteractiveUI', 'CaliperUI']

class InteractiveUI:
    def __init__(self, figsize=(6, 6), adsorb_pixed=10):
        self._figsize = figsize
        self._adsorb_pixed = adsorb_pixed
        self._flag_on_click = False
        self._select_pt = None
        self._last_time = time.time()
        self._parts = {}
        self.dataset = None
        self.cur_index=0
        self.img_length = 0
        self.play_step = 0.75
        self._autoplay_thread = None
        self.if_play = False
        self._init_play()

    def _init_play(self):
        self._w_forward = widgets.Button(
            description='',
            disabled=False,
            button_style='info',
            icon='step-forward',
            layout = Layout(height='30px', width='40px')
        )

        self._w_play = widgets.Button(
            description='',
            disabled=False,
            button_style='info',
            icon='play',
            layout = Layout(height='30px', width='40px')
        )

        self._w_backup = widgets.Button(
            description='',
            disabled=False,
            button_style='info',
            icon='step-backward',
            layout = Layout(height='30px', width='40px')
        )

        self._w_img_slider = widgets.IntSlider(
            value=0,
            min=1,
            max=10,
            step=1,
            description='index:',
            disabled=False,
            continuous_update=False,
            layout = Layout(height='30px', width='300px')
        )

    def _set_control_pts(self, control_pts):
        for key in control_pts.keys():
            control_pts[key] = np.array(control_pts[key])
        self._control_pts = control_pts

    def _get_d(self, start_pt, end_pt):
        d = np.linalg.norm(start_pt - end_pt).item()
        return d

    def _auto_add_one(self, curve, order=None):
        if order is not None:
            curve.set_zorder(order)
        if curve.__class__.__name__ == 'Line2D':
            self.ax.add_line(curve)
        else:
            self.ax.add_patch(curve)

    def _auto_add(self, curve, order=None):
        if type(curve) is list:
            for c in curve:
                self._auto_add_one(c, order=order)
        else:
            self._auto_add_one(curve, order=order)

    def _auto_remove_one(self, curve):
        try:
            curve.remove()
        except:
            pass

    def _auto_remove(self, curve):
        if type(curve) is list:
            for c in curve:
                self._auto_remove_one(c)
        else:
            self._auto_remove_one(curve)        

    def _select(self, cur_pt):
        match_better = None
        min_distance = 10000
        for key in self._control_pts.keys():
            distance = self._get_d(self._control_pts[key], cur_pt)
            if distance <= self._adsorb_pixed and distance < min_distance:
                match_better = key
                min_distance = distance
        return match_better

    def _update_control_pts(self, new_pt):
        raise NotImplementedError

    def update_widget(self):
        raise NotImplementedError

    def _update(self):
        raise NotImplementedError

    def auto_play(self):
        while self.if_play:
            self.forward(None)
            time.sleep(self.play_step)

    def update_dataset(self):
        new_img = self.dataset[self.cur_index-1]

        if type(new_img) is str:
            img_path = new_img
            img = cv2.imread(new_img, cv2.IMREAD_GRAYSCALE)
        else:
            img = new_img
            if len(img.shape)!=2:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img_path = None

        self.img = img
        self.img_path = img_path
        self.img_w = self.img.shape[1]
        self.img_h = self.img.shape[0]

        if self.offset_func is not None:
            self.param._load_json(self._get_save_param()._get_json())
            self.offset = None
            self.offset = self.offset_func(self.img)
            if self.offset is None:
                if self.if_play:
                    self._w_play.icon = 'play'
                    self.if_play = False
                    time.sleep(0.75)
            else:
                self._transform_by_offset()

        plt.cla()
        self.ax.set_xlim(0, self.img_w)
        self.ax.set_ylim(self.img_h, 0)
        plt.imshow(self.img, cmap='gray')
        if self._show_result:
            self._run(None)
        else:
            self._update_shape({'name':'set'})
            self.update_widget()

    def change_img(self, event):
        if event['name'] == 'value':
            self.cur_index = event['new']
            self.update_dataset()

    def forward(self, event):
        if self._w_img_slider.value == self.img_length:
            self._w_img_slider.value = 1
        else:
            self._w_img_slider.value += 1

    def backup(self, event):
        if self._w_img_slider.value == 1:
            self._w_img_slider.value = self.img_length
        else:
            self._w_img_slider.value -= 1

    def play(self, event):
        if not self.if_play:
            self._w_play.icon = 'stop'
            self.if_play = True
            self._autoplay_thread = threading.Thread(target=self.auto_play)
            self._autoplay_thread.start()
        else:
            self._w_play.icon = 'play'
            self.if_play = False
            self._autoplay_thread.join()

    def show(self, img):
        if type(img) is list:
            self.dataset = img
            self._w_forward.on_click(self.forward)
            self._w_play.on_click(self.play)
            self._w_backup.on_click(self.backup)
            self._w_img_slider.observe(self.change_img)
            self.img_length = len(self.dataset)
            self._w_img_slider.max = self.img_length
            img = img[0]
        else:
            self.dataset = None

        if type(img) is str:
            self.img_path = img
            self.img = cv2.imread(self.img_path, cv2.IMREAD_GRAYSCALE)
            self.img_w = self.img.shape[1]
            self.img_h = self.img.shape[0]
        elif type(img).__name__ == 'PosixPath':
            self.img_path = str(img)
            self.img = cv2.imread(self.img_path, cv2.IMREAD_GRAYSCALE)
            self.img_w = self.img.shape[1]
            self.img_h = self.img.shape[0]
        else:
            if len(img.shape)!=2:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            self.img = img
            self.img_path = None
            self.img_w = self.img.shape[1]
            self.img_h = self.img.shape[0]

        self.fig, self.ax = plt.subplots(figsize=self._figsize)
        plt.connect('button_press_event', self._on_click)
        plt.connect('button_release_event', self._on_release)
        plt.connect('motion_notify_event', self._on_move)
        self.ax.set_xlim(0, self.img_w)
        self.ax.set_ylim(self.img_h, 0)
        plt.imshow(self.img, cmap='gray')
        self.offset_func = None

    def _update_by_control_point(self, new_pt):
        if self._select_pt is not None:
            self._update_control_pts(new_pt)
            self.update_widget()

    def _update_fig(self, parts, refresh=True):
        for key in self._parts.keys():
            self._auto_remove(self._parts[key])

        for key in parts.keys():
            part = parts[key]
            attr_dict = {'type':None, 'fill':False, 'fill_color':'blue', 'line_color':'red',
                              'line_width':3, 'line_style':'-', 'alpha':1, 'order':None}
            for attribute in attr_dict.keys():
                if attribute in part.keys():
                    attr_dict[attribute] = part[attribute]

            part_type = attr_dict['type']
            fill = attr_dict['fill']
            fill_color = attr_dict['fill_color']
            line_color = attr_dict['line_color']
            line_width = attr_dict['line_width']
            line_style = attr_dict['line_style']
            alpha = attr_dict['alpha']
            order = attr_dict['order']
            assert part_type is not None

            if part_type == 'line':
                linex = (part['begin_x'], part['end_x'])
                liney = (part['begin_y'], part['end_y'])
                curve = mlines.Line2D(linex, liney, lw=line_width, ls=line_style, alpha=alpha, color=line_color)

            if part_type == 'cross':
                x, y = part['x'], part['y']
                r = part['r']
                linex1 = (x-r, x+r)
                liney1 = (y-r, y+r)
                linex2 = (x-r, x+r)
                liney2 = (y+r, y-r)
                curve = [mlines.Line2D(linex1, liney1, lw=line_width, ls=line_style, alpha=alpha, color=line_color),
                        mlines.Line2D(linex2, liney2, lw=line_width, ls=line_style, alpha=alpha, color=line_color)]

            if part_type == 'circle':
                circle_center = (part['x'], part['y'])
                r = part['r']
                curve = mpatches.Circle(circle_center, r, ec=line_color, fc=fill_color, fill=fill)

            if part_type == 'rectangle':
                x, y = part['x'], part['y']
                w, h = part['w'], part['h']
                t = part['t']
                dx = (-w*math.cos(t) + h*math.sin(t))/2
                dy = (-w*math.sin(t) - h*math.cos(t))/2
                new_x = x + dx
                new_y = y + dy
                angle = t / math.pi * 180
                curve = mpatches.Rectangle((new_x, new_y), w, h, alpha=alpha, angle=angle,
                                           ec=line_color, fc=fill_color, fill=fill)

            if part_type == 'arrow':
                arrow_begin_x = part['x']
                arrow_begin_y = part['y']
                arrow_vx = part['vx']
                arrow_vy = part['vy']
                curve = mpatches.Arrow(arrow_begin_x, arrow_begin_y, arrow_vx, arrow_vy, line_width,
                              ec=line_color, fc=fill_color, fill=fill)
            
            if part_type == 'arc':
                cx, cy = part['x'], part['y']
                r = part['r'] * 2
                start_t, end_t = -part['end_t'], -part['start_t']
                curve = mpatches.Arc((cx,cy), r, r, angle=0, theta1=start_t, theta2=end_t,
                                     color=line_color, ls=line_style, alpha=alpha, lw=line_width)

            self._parts[key] = curve
            self._auto_add(self._parts[key], order=order)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def _on_click(self, event):
        if event.button is MouseButton.LEFT:
            self._flag_on_click = True
            cur_pt = np.array([event.xdata, event.ydata])
            self._select_pt = self._select(cur_pt)
            self._update_by_control_point(cur_pt)

    def _on_release(self, event):
        if event.button is MouseButton.LEFT:
            self._flag_on_click = False
            cur_pt = np.array([event.xdata, event.ydata])
            self._update_by_control_point(cur_pt)
            self._select_pt=None

    def _on_move(self, event):
        if self._flag_on_click and event.inaxes and time.time() - self._last_time > 0.02:
            cur_pt = np.array([event.xdata, event.ydata])
            self._update_by_control_point(cur_pt)
            self._last_time = time.time()


class CaliperUI(InteractiveUI):
    def __init__(self, figsize=(9, 5), adsorb_pixed=10):
        super().__init__(figsize=figsize, adsorb_pixed=adsorb_pixed)
        self.w = 30
        self.h = 10
        self.num_measures = 6
        self.offset = None
        self._result = None
        self._c = None
        self._show_result = False
        self._hide = False
        self.offset_func = None
        self._set = True
        self._output = widgets.Textarea(
            value='',
            placeholder='',
            description='Output:',
            layout=Layout(height='150px', width='300px')
        )
        self._w_run = widgets.Button(
            description='Run',
            button_style='',
            layout=Layout(height='auto', width='210px')
        )
        self._init_shape_widget()
        self._init_edge_widget()
        self._init_fit_widget()
        self._connect()

    def _init_shape_widget(self):
        self._w_width = widgets.BoundedFloatText(
            value=30,
            min=1,
            max=10000,
            step=1,
            description='Length1:',
            disabled=False,
            layout=Layout(height='auto', width='150px')
        )

        self._w_height = widgets.BoundedFloatText(
            value=10,
            step=1,
            min=1,
            max=10000,
            description='Length2:',
            disabled=False,
            layout=Layout(height='auto', width='150px')
        )

        self._w_num = widgets.BoundedIntText(
            value=6,
            step=1,
            min=3,
            max=100,
            description='Measure:',
            disabled=False,
            layout=Layout(height='auto', width='150px')
        )

    def _init_edge_widget(self):
        self._w_sigma = widgets.BoundedFloatText(
            value=1,
            min=0,
            max=100,
            step=0.01,
            description='Sigma:',
            disabled=False,
            layout=Layout(height='auto', width='150px')
        )

        self._w_threshold = widgets.BoundedFloatText(
            value=30,
            min=0,
            max=255,
            step=1,
            description='Threshold:',
            disabled=False,
            layout=Layout(height='auto', width='150px')
        )

        self._w_select = widgets.Dropdown(
            options=['all', 'first', 'last'],
            value='all',
            description='Select:',
            disabled=False,
            layout=Layout(height='auto', width='200px')
        )

        self._w_transition = widgets.Dropdown(
            options=['all', 'positive', 'negative'],
            value='positive',
            description='Transition:',
            disabled=False,
            layout=Layout(height='auto', width='200px')
        )

        self._w_interpolation = widgets.Dropdown(
            options=['nearest neighbor', 'bicubic', 'bilinear'],
            value='nearest neighbor',
            description='Interpolation:',
            disabled=False,
            layout=Layout(height='auto', width='200px')
        )

    def _init_fit_widget(self):
        self._w_min_score = widgets.BoundedFloatText(
            value=0.7,
            min=0,
            max=1,
            step=0.01,
            description='Min score:',
            layout=Layout(height='auto', width='150px')
        )

        self._w_distance_threshold = widgets.BoundedFloatText(
            value=3.5,
            min=0,
            max=100,
            step=0.1,
            description='Disrance_T:',
            layout=Layout(height='auto', width='150px')
        )

        self._w_max_num_iterations = widgets.BoundedIntText(
            value=-1,
            min=-1,
            max=10000,
            step=1,
            description='Max Iter:',
            layout=Layout(height='auto', width='150px')
        )

        self._w_hide = widgets.Button(
            description='Hide Tool',
            button_style='',
            layout=Layout(height='auto', width='120px')
        )

    def _connect(self):
        self._w_threshold.observe(self._update_edge)
        self._w_select.observe(self._update_edge)
        self._w_transition.observe(self._update_edge)
        self._w_interpolation.observe(self._update_edge)
        self._w_min_score.observe(self._update_fit)
        self._w_distance_threshold.observe(self._update_fit)
        self._w_max_num_iterations.observe(self._update_fit)
        self._w_sigma.observe(self._update_edge)
        self._w_hide.on_click(self._hide_caliper)
        self._w_run.on_click(self._run)

    def _unconnect(self):
        self._w_threshold.unobserve_all()
        self._w_select.unobserve_all()
        self._w_transition.unobserve_all()
        self._w_interpolation.unobserve_all()
        self._w_min_score.unobserve_all()
        self._w_distance_threshold.unobserve_all()
        self._w_max_num_iterations.unobserve_all()
        self._w_sigma.unobserve_all()
        self._w_hide.unobserve_all()
        self._w_run.unobserve_all()

    def to_json(self, save_path):
        import json
        json_dict = {}
        save_param = self._get_save_param()
        param_json = save_param._get_json()
        json_dict['param'] = param_json
        json_dict['figsize'] = self._figsize
        json_dict['adsorb_pixed'] = self._adsorb_pixed
        with open(save_path, "w") as f:
            json.dump(json_dict, f)
            print("json保存完成...")

    @classmethod
    def from_json(cls, json_path):
        with open(json_path, 'r') as load_f:
            load_dict = json.load(load_f)
            fct = cls(figsize=load_dict['figsize'],adsorb_pixed=load_dict['adsorb_pixed'])
            fct.param._load_json(load_dict['param'])
            fct.if_param_init=True
        return fct

    def _offset_pt(self, pt, offset):
        x0, y0 = pt
        x, y, t = offset
        t = t / 180 * math.pi
        new_x = x0*math.cos(t) + y0*math.sin(t) + x
        new_y = y0*math.cos(t) - x0*math.sin(t) + y
        return (new_x, new_y)

    def _reverse_offset_pt(self, pt, offset):
        x0, y0 = pt
        x, y, t = offset
        t = t / 180 * math.pi
        x0 = x0 - x
        y0 = y0 - y
        new_x = x0*math.cos(-t) + y0*math.sin(-t)
        new_y = y0*math.cos(-t) - x0*math.sin(-t)
        return (new_x, new_y)

    def _update_control_pts(self, new_pt, update_pt=True):
        if self._hide:
            return
        if self._select_pt is not None:
            self._show_result = False
            if update_pt:
                self._control_pts[self._select_pt] = new_pt

    def _hide_caliper(self, event):
        if self._hide:
            self._hide = False
            self._w_hide.description='Hide Tool'
        else:
            self._hide = True
            self._w_hide.description='Show Tool'
        self.update_widget()

    def _calc_wh(self, wh_coor):
        local = len(self.rectangles) // 2
        rect = self.rectangles[local]
        x, y, w, h, t = rect
        a, b = wh_coor[0].item() - x, wh_coor[1].item() - y
        w = abs(a*math.cos(t) + b*math.sin(t))*2
        h = abs(a*math.sin(t) - b*math.cos(t))*2
        return w, h

    def _update_wh_coor(self):
        local = len(self.rectangles) // 2
        rect = self.rectangles[local]
        x, y, w, h, t = rect
        dx = (w*math.cos(t) + h*math.sin(t))/2
        dy = (w*math.sin(t) - h*math.cos(t))/2
        new_x = dx + x
        new_y = dy + y
        self._control_pts['wh_coor'] = np.array((new_x, new_y))

    def _update_fit(self, event=None):
        if event['name'] == 'set':
            # set _C object param
            fp = FitParam()
            fp.min_score = self.param.fit.min_score
            fp.distance_threshold = self.param.fit.distance_threshold
            fp.max_num_iterations = self.param.fit.max_num_iterations
            self._c.set_fit_param(fp)
            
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
            self._c.set_fit_param(fp)
            
            if self._show_result:
                self._run(None)

    def _update_edge(self, event=None):
        ep = self._c_class.EdgeParam()
        select_dict = {'all':ep.SelectAll, 'first':ep.SelectFirst, 'last':ep.SelectLast}
        transition_dict = {'all':ep.TransitionAll, 'positive':ep.TransitionPositive, 'negative':ep.TransitionNegative}
        interpolation_dict = {'nearest neighbor':ep.InterpolationNearestNeighbor,
                              'bicubic':ep.InterpolationBicubic, 'bilinear':ep.InterpolationBilinear}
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
            self._c.set_edge_param(ep)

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
            self._c.set_edge_param(ep)

            if self._show_result:
                self._run(None)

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

    def run(self, img_path, show=False, offset=None):
        self._show_result=False
        if type(img_path) is str:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        elif type(img_path).__name__ == 'PosixPath':
            self.img_path = str(img_path)
            self.img = cv2.imread(self.img_path, cv2.IMREAD_GRAYSCALE)
            self.img_w = self.img.shape[1]
            self.img_h = self.img.shape[0]
        else:
            img = img_path
            if len(img.shape)!=2:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            img_path = None

        if self.offset is not None:
            self.param._load_json(self._get_save_param()._get_json())
            self.offset = None
        if offset is not None:
            self.offset = offset
            self._transform_by_offset()
        if show:
            self.img = img
            self.img_path = img_path
            self.img_w = self.img.shape[1]
            self.img_h = self.img.shape[0]
            self.ax.set_xlim(0, self.img_w)
            self.ax.set_ylim(self.img_h, 0)
            plt.cla()
            plt.imshow(self.img, cmap='gray')
            self._run(None)
            return self.result
        else:
            self._update_shape({'name':'set'})
            self._update_edge({'name':'set'})
            self._update_fit({'name':'set'})
            c_result = self._c.run(img)
            self._result = c_result
            result = self._get_result(c_result)
            self.result = result
            return result
