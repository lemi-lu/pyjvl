'''
Copyright (C) 2022 JABIL

'''
import torch
import cv2
import math
import numpy as np
import os.path as osp
from PIL import Image
from bokeh.plotting import figure, show
from bokeh.models import ColumnDataSource, Column, Row, PreText
from bokeh.models.tools import WheelZoomTool, BoxZoomTool
from bokeh.events import MouseMove as MouseMoveEvent
from bokeh.events import DoubleTap as DoubleTapEvent
from bokeh.io import output_notebook
from bokeh.resources import INLINE
from bokeh.models.callbacks import CustomJS
from ..utilities.image import get_img_shape
from ..utilities.color import pick_color
from .label_info import *
output_notebook(INLINE)


def _img_tensor_to_img(img_t):
    if img_t.dtype == torch.float32:
        img_t = img_t * 255
        img_t = img_t.type(torch.uint8)

    assert img_t.dtype == torch.uint8
    assert img_t.dim() == 3

    img = img_t.permute((1,2,0)).cpu().numpy()
    if img.shape[2] == 1:
        img = img[:, :, 0]
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2RGBA)
        img_h, img_w = img.shape[:2]
        img = img.view(dtype=np.uint32).reshape(img_h, img_w)
    return img


def _draw_classification_label_info_on_figure(fig, info, labelset, is_predict):
    text = info['labels']
    if is_predict:
        text = [f'{label}:{score:0.2}' for label, score in zip(info['labels'], info['scores'])]
    x = [fig.x_range.end/2 if is_predict else 0] * len(text)
    y = [(i+1)*18 for i in range(len(text))]
    color = [pick_color(labelset.index(l)) if l in labelset else pick_color(i) for i, l in enumerate(info['labels'])]
    data = ColumnDataSource(dict(x=x, y=y, color=color, text=text))
    fig.text(source=data, x_offset=1, y_offset=1, text_font_size='10pt',
             color='color', text_alpha=0.7, text_font_style='bold')


def _draw_objdetection_label_info_on_figure(fig, info, labelset, is_predict):
    text = info['labels']
    if is_predict:
        text = [f'{label}:{score:0.2}' for label, score in zip(info['labels'], info['scores'])]
    color = [pick_color(labelset.index(l)) if l in labelset else pick_color(i) for i, l in enumerate(info['labels'])]
    tx, ty, x, y, w, h = [], [], [], [], [], []
    for box in info['boxes']:
        _l,_t,_r,_b = box.cpu().numpy()
        tx.append(_l)
        ty.append(_t)
        x.append((_l+_r)/2)
        y.append((_t+_b)/2)
        w.append(_r-_l)
        h.append(_b-_t)
    data = ColumnDataSource(dict(tx=tx, ty=ty, x=x, y=y, w=w, h=h, color=color, text=text))
    fig.text(x='tx', y='ty', source=data, x_offset=0, y_offset=0, text_font_size='10pt',
             color='color', text_alpha=0.7, text_font_style='bold')
    line_dash = 'dashed' if is_predict else 'solid'
    fig.rect(x='x', y='y', width='w', height='h', source=data, line_color='color',
             line_width=2, line_alpha=1.0, fill_alpha=0.05, line_dash=line_dash)


def _draw_objdetection_oriented_label_info_on_figure(fig, info, labelset, is_predict):
    text = info['labels']
    if is_predict:
        text = [f'{label}:{score:0.2}' for label, score in zip(info['labels'], info['scores'])]
    color = [pick_color(labelset.index(l)) if l in labelset else pick_color(i) for i, l in enumerate(info['labels'])]
    tx, ty, x, y, w, h, r, tr = [], [], [], [], [], [], [], []
    tri_x, tri_y = [], []
    for rot_box in info['rot_boxes']:
        _x, _y, _w, _h, _r = rot_box.cpu().numpy()
        rad = math.radians(_r)
        p1x = _x + 0.5 * _w * math.cos(rad)
        p1y = _y - 0.5 * _w * math.sin(rad)
        tri_x.append(p1x)
        tri_y.append(p1y)
        x.append(_x)
        y.append(_y)
        w.append(_w)
        h.append(_h)
        r.append(_r)
        tr.append(_r - 90.0)
        tx.append(_x)
        ty.append(_y)
    data = ColumnDataSource(dict(tx=tx, ty=ty, tr=tr, x=x, y=y, w=w, h=h, r=r,
        tri_x=tri_x, tri_y=tri_y, color=color, text=text))
    fig.text(x='tx', y='ty', source=data, x_offset=0, y_offset=0, text_font_size='10pt',
             color='color', text_alpha=0.7, text_font_style='bold')
    line_dash = 'dashed' if is_predict else 'solid'
    fig.rect(x='x', y='y', width='w', height='h', angle='r', source=data, line_color='color',
             angle_units='deg', line_width=2, line_alpha=1.0, fill_alpha=0.05, line_dash=line_dash)
    fig.circle(x='tri_x', y='tri_y', size=7, angle='tr', source=data,
               line_color='color', fill_color='color', line_width=1,
               angle_units='deg', line_alpha=1.0, fill_alpha=1.0)


def _draw_instanceseg_label_info_on_figure(fig, info, labelset, is_predict):
    text = info['labels']
    if is_predict:
        text = [f'{label}:{score:0.2}' for label, score in zip(info['labels'], info['scores'])]
    color = [pick_color(labelset.index(l)) if l in labelset else pick_color(i) for i, l in enumerate(info['labels'])]
    tx, ty, x, y = [], [], [], []
    for poly in info['polygons']:
        poly = np.array(poly)
        x.append(poly[:, 0])
        y.append(poly[:, 1])
        tx.append(poly[:, 0].mean())
        ty.append(poly[:, 1].mean())
    data = ColumnDataSource(dict(tx=tx, ty=ty, x=x, y=y, color=color, text=text))
    fig.text(x='tx', y='ty', source=data, x_offset=0, y_offset=0, text_font_size='10pt',
             color='color', text_alpha=0.7, text_font_style='bold')
    line_dash = 'dashed' if is_predict else 'solid'
    fig.patches(xs='x', ys='y', source=data, line_color='color',
                line_width=2, line_alpha=1.0, fill_alpha=0.05, line_dash=line_dash)


def _draw_semanticseg_label_info_on_figure(fig, info, labelset, is_predict):
    text = list(set(info['labels']))
    if is_predict:
        text = [f'{label}:{score:0.2}' for label, score in zip(info['labels'], info['scores'])]
    text_color = [pick_color(labelset.index(l)) if l in labelset else pick_color(i) for i, l in enumerate(info['labels'])]
    x = [fig.x_range.end/2 if is_predict else 0] * len(text)
    y = [(i+1)*18 for i in range(len(text))]
    text_data = ColumnDataSource(dict(x=x, y=y, color=text_color, text=text))
    fig.text(source=text_data, x_offset=1, y_offset=1, text_font_size='10pt',
             color='color', text_alpha=0.7, text_font_style='bold')

    xs, xe, y, color = [], [], [], []
    for label, region in zip(info['labels'], info['regions']):
        for _xs, _xe, _y in region:
            xs.append(_xs)
            xe.append(_xe+1)
            y.append(_y)
            color.append(pick_color(labelset.index(label), is_predict))
    data = ColumnDataSource(dict(xs=xs, xe=xe, y=y, color=color))
    line_alpha = 0.1
    fig.hbar(y='y', height=1, left='xs', right='xe', color='color', source=data,
             line_alpha=line_alpha, fill_alpha=0.2)


def _draw_label_info_on_figure(fig, info, labelset, is_predict):
    if isinstance(info, ClassificationLabelInfo):
        _draw_classification_label_info_on_figure(fig, info, labelset, is_predict)
    elif isinstance(info, ObjDetectionLabelInfo):
        _draw_objdetection_label_info_on_figure(fig, info, labelset, is_predict)
    elif isinstance(info, ObjDetectionOrientedLabelInfo):
        _draw_objdetection_oriented_label_info_on_figure(fig, info, labelset, is_predict)
    elif isinstance(info, InstanceSegmLabelInfo):
        _draw_instanceseg_label_info_on_figure(fig, info, labelset, is_predict)
    elif isinstance(info, SemanticSegmLabelInfo):
        _draw_semanticseg_label_info_on_figure(fig, info, labelset, is_predict)


class DatasetVis:
    def __init__(self, dataset, idxs=None, ncols=5, nrows=1,
            size=320, sync_axes=False,
            selected_transform='With Transform'):
        '''
        '''
        self.dataset = dataset
        if idxs != None:
            self.dataset = dataset.filter_by_idxs(idxs)
        self.selected_dataset = self.dataset
        self.idx = 0
        self.ncols = ncols
        self.nrows = nrows
        self.size = size
        self.sync_axes = sync_axes
        self.selected_transform = selected_transform
        self.splitset = ['train', 'val', 'test']
        self.selected_splitset = self.splitset
        self.labelset = dataset.labelset()
        self.ground_truth_selected_labelset = self.labelset
        self.predict_selected_labelset = self.labelset
        self.score_threshold = 0.0
        self._rendor()

    def _get_config_widgets(self):
        from ipywidgets import widgets, Layout

        layout=Layout(height='auto', width='240px', margin="0px")
        self.splitset_selector = widgets.SelectMultiple(
            options=self.splitset,
            value=self.selected_splitset,
            rows=len(self.splitset),
            description='Split Set',
            disabled=False,
            layout=layout,
        )

        self.ground_truth_labelset_selector = widgets.SelectMultiple(
            options=self.labelset,
            value=self.ground_truth_selected_labelset,
            rows=7,
            description='GroundTruth:',
            disabled=False,
            layout=layout,
        )

        self.predict_labelset_selector = widgets.SelectMultiple(
            options=self.labelset,
            value=self.predict_selected_labelset,
            rows=7,
            description='Predict:',
            disabled=False,
            layout=layout,
        )

        self.score_threshold_selector = widgets.FloatSlider(
            value=self.score_threshold,
            min=0,
            max=1.0,
            step=0.05,
            description='Socre:',
            disabled=False,
            continuous_update=False,
            orientation='horizontal',
            readout=True,
            readout_format='f',
            layout=layout,
        )

        self.transform_selector = widgets.Select(
            options=['With Transform', 'Without Transform', 'Debug Transform'],
            value=self.selected_transform,
            rows=3,
            description='Transform:',
            disabled=False,
            layout=layout,
        )

        self.cols_selector = widgets.IntSlider(
            value=self.ncols,
            min=1,
            max=50,
            step=1,
            description='Cols:',
            disabled=False,
            continuous_update=False,
            orientation='horizontal',
            readout=True,
            readout_format='d',
            layout=layout,
        )

        self.rows_selector = widgets.IntSlider(
            value=self.nrows,
            min=1,
            max=10,
            step=1,
            description='Rows:',
            disabled=False,
            continuous_update=False,
            orientation='horizontal',
            readout=True,
            readout_format='d',
            layout=layout,
        )

        self.size_selector = widgets.IntSlider(
            value=self.size,
            min=200,
            max=1000,
            step=20,
            description='Size:',
            disabled=False,
            continuous_update=False,
            orientation='horizontal',
            readout=True,
            readout_format='d',
            layout=layout,
        )

        self.syncaxes_selector = widgets.Checkbox(
            value=self.sync_axes,
            description='SyncAxes',
            disabled=False,
            indent=True,
            layout=layout,
        )

        _layout = Layout(height='auto', margin="0px")
        return widgets.HBox([widgets.VBox([self.cols_selector, self.rows_selector,
            self.size_selector, self.syncaxes_selector], layout=_layout),
            widgets.VBox([self.splitset_selector, self.transform_selector], layout=_layout),
            self.ground_truth_labelset_selector,
            widgets.VBox([self.predict_labelset_selector, self.score_threshold_selector], layout=_layout)], layout=_layout)

    def _select_dataset(self):
        def _filter_func(item):
            ground_truth_info = item['info'].get_ground_truth_info()
            predict_info = item['info'].get_predict_info()
            if ground_truth_info.split_type not in self.selected_splitset:
                return False
            ground_truth_labels = ground_truth_info['labels'] if ground_truth_info['labels'] else ['background']
            predict_labels = predict_info['labels'] if predict_info['labels'] else ['background']
            if (set(ground_truth_labels) & set(self.ground_truth_selected_labelset) and
                set(predict_labels) & set(self.predict_selected_labelset)):
                return True
            return False
        dataset = self.dataset.filter_by_func(_filter_func)
        dataset.infos = dataset.infos.filter(lambda item: True if item['score'] is None else item['score'] > self.score_threshold)
        if self.selected_transform == 'Without Transform':
            dataset.set_numpy_tfms([], [])
            dataset.set_tensor_tfms([], [])
        return dataset

    def _update_config(self):
        if hasattr(self, 'cols_selector'):
            self.ncols = self.cols_selector.value
            self.nrows = self.rows_selector.value
            self.size = self.size_selector.value
            self.sync_axes = self.syncaxes_selector.value
            self.selected_transform = self.transform_selector.value
            self.ground_truth_selected_labelset = self.ground_truth_labelset_selector.value
            self.predict_selected_labelset = self.predict_labelset_selector.value
            self.selected_splitset = self.splitset_selector.value
            self.score_threshold = self.score_threshold_selector.value
            dataset = self._select_dataset()
            if dataset.imgs != self.selected_dataset.imgs:
                self.idx = 0
            self.selected_dataset = dataset
            self._rendor()

    @classmethod
    def new_btn_widget(cls, label, handler=None, style=None, layout=None):
        "Return a Button widget with specified `handler`."
        from ipywidgets import widgets
        btn = widgets.Button(description=label, layout=layout)
        if handler is not None: btn.on_click(handler)
        if style is not None: btn.button_style = style
        return btn

    def _get_navigate_bar(self):
        from ipywidgets import widgets, Layout
        batch = self.ncols * self.nrows
        half_batch = int(batch / 2)
        prev_btn = self.new_btn_widget('Prev batch', style="info",
                                       handler=lambda _: self._update_step(-batch),
                                        layout=Layout(height='auto', width='100px'))
        half_prev_btn = self.new_btn_widget('Prev', style="info",
                                                handler=lambda _: self._update_step(-half_batch),
                                                layout=Layout(height='auto', width='60px'))
        half_next_btn = self.new_btn_widget('Next', style="primary",
                                                handler=lambda _: self._update_step(half_batch),
                                                layout=Layout(height='auto', width='60px'))
        next_btn = self.new_btn_widget('Next batch', style="primary",
                                           handler=lambda _: self._update_step(batch),
                                           layout=Layout(height='auto', width='100px'))

        progress_bar = widgets.IntSlider(self.idx, 0, max(len(self.selected_dataset) - 1, 0), step=batch,
                                         description=' Index:',
                                         continuous_update=False,
                                         readout=True,
                                         readout_format='d',
                                         layout=Layout(width='40%'))
        progress_bar.observe(lambda change: self._update_index(change['new']), names='value')
        progress_txt = widgets.Label('Total: {}'.format(len(self.selected_dataset)),
                                     layout=Layout(width='10%'))

        refresh_btn = self.new_btn_widget('Update', style="warning",
                                   handler=lambda _: self._update_config(),
                                   layout=Layout(height='auto', width='100px'))

        nvi_bar = widgets.HBox([prev_btn, half_prev_btn, half_next_btn, next_btn,
                                refresh_btn, progress_bar, progress_txt])
        return nvi_bar

    def _update_index(self, idx):
        self.idx = idx % len(self.selected_dataset)
        self._rendor()

    def _update_step(self, step):
        idx = self.idx + step
        self._update_index(idx)

    def _get_figure_size_and_xy_range(self, img_w, img_h):
        frame_width = self.size
        frame_height = int(img_h * (frame_width / img_w))

        x_range = (0, img_w)
        y_range = (img_h, 0)
        if self.sync_axes and self._first_img_figure is not None:
            x_range = self._first_img_figure.x_range
            y_range = self._first_img_figure.y_range

        return (frame_width, frame_height), (x_range, y_range)

    def _get_single_img_figure(self, i):
        # get img and info
        item = self.selected_dataset[i]
        img_path = item['img_path']
        img = _img_tensor_to_img(item['img'])
        img_flipud = np.flipud(img)
        img_h, img_w = img.shape

        # get figure size and xy_range
        frame_size, xy_range = self._get_figure_size_and_xy_range(img_w, img_h)

        # create figure
        p = figure(x_range=xy_range[0], y_range=xy_range[1],
                   frame_width=frame_size[0], frame_height=frame_size[1],
                   x_axis_type=None, y_axis_type=None,
                   width_policy='min', height_policy='min',
                   tools=['reset', 'pan'])

        # add figure tools
        bbox_zoom = BoxZoomTool(match_aspect=True)
        wheel_zoom = WheelZoomTool(dimensions='both', zoom_on_axis=False, maintain_focus=True)
        p.add_tools(bbox_zoom, wheel_zoom)
        p.toolbar.active_scroll = wheel_zoom
        if img.dtype == np.uint8:
            p.image(image=[img_flipud], x=[0], y=[img_h], dw=[img_w], dh=[img_h], palette="Greys256")
        else:
            p.image_rgba(image=[img_flipud], x=0, y=img_h, dw=img_w, dh=img_h)

        # draw label info
        info = item['info']
        ground_truth_info = info.get_ground_truth_info()
        predict_info = info.get_predict_info()
        _draw_label_info_on_figure(p, ground_truth_info, self.labelset, False)
        _draw_label_info_on_figure(p, predict_info, self.labelset, True)

        # show img info
        img_info_text = PreText(sizing_mode='stretch_width', default_size=200)
        img_info_text.text = 'Set:{}, Path:{}'.format(item['info'].split_type, img_path)

        # show pixel info
        pixel_info_text = PreText(sizing_mode='stretch_width', default_size=200)
        pixel_info_text.text = 'X: ,Y: ,V: '

        # pixel info update when mouse move
        p.js_on_event(MouseMoveEvent, CustomJS(args=dict(info_text=pixel_info_text, img=img, is_rgba=img.dtype == np.uint32), code="""
            const x = parseInt(Number(cb_obj["x"]));
            const y = parseInt(Number(cb_obj["y"]));
            info_text.text = "X:" + String(x) + ",Y:" + String(y) + ",V:";
            if (is_rgba) {
                const rgba = img[y][x];
                const r = (rgba >> 0) & 0xff;
                const g = (rgba >> 8) & 0xff;
                const b = (rgba >> 16) & 0xff;
                info_text.text += String(r) + "," + String(g) + "," + String(b);
            } else {
                const pixel = img[y][x];
                info_text.text += pixel;
            }
        """))

        if self._first_img_figure is None:
            self._first_img_figure = p
        return Column(children=[pixel_info_text, p, img_info_text])

    def _show_dataset_with_bokeh(self):
        col_layout = []
        self._first_img_figure = None
        for row in range(self.nrows):
            row_layout = []
            for col in range(self.ncols):
                i = row * self.ncols + col + self.idx
                if i >= len(self.selected_dataset):
                    break
                p = self._get_single_img_figure(i)
                row_layout.append(p)
            if row_layout:
                col_layout.append(Row(*row_layout))
        if col_layout:
            doc = Column(children=col_layout)
            show(doc)

    def _rendor(self):
        from IPython.display import clear_output, display
        config_widgets = self._get_config_widgets()
        navigate_bar = self._get_navigate_bar()
        clear_output()
        display(config_widgets)
        display(navigate_bar)
        self._show_dataset_with_bokeh()
