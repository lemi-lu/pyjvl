'''
Copyright (C) 2022 JABIL

'''

import plotly.graph_objs as go
from ipywidgets import interactive, HBox, VBox, widgets, Layout, interact
from pyjvl.core.utilities.color import *

__all__ = ['InteractiveChart']


class InteractiveChart:
    def __init__(self, session, labelset, pdata, img_shape=None):
        self.pdata = pdata
        self.labelset = labelset
        self.img_shape = img_shape
        self.split_label = True
        self.score_range = (0, 1)
        self.sample_id_lst = []
        self.session = session
        self.fiftyone_dataset = self.session.dataset
        for index, sample in enumerate(self.fiftyone_dataset):
            self.sample_id_lst.append(sample.id)
        self.dataset_type = self.fiftyone_dataset[self.sample_id_lst[0]].ground_truth.__class__.__name__
        self.ground_truth_labelset = []
        self.predict_labelset = []
        for label in self.labelset:
            if not label.startswith('P:'):
                self.ground_truth_labelset.append(label)
        for label in self.labelset:
            if label.startswith('P:'):
                self.predict_labelset.append(label[2:])

        self.ground_truth_labelset.sort()
        self.predict_labelset.sort()
        self.ground_truth_labelset = ['none'] + self.ground_truth_labelset
        self.predict_labelset = ['none'] + self.predict_labelset
        self.valid_columns = [i for i in self.pdata.columns if i not in ['img_idx', 'label_idx']]
        self.valid_columns.sort()
        self.init_weight()

    def init_weight(self):
        self.ground_truth_labelset_selector = widgets.SelectMultiple(
            options=self.ground_truth_labelset,
            value=self.ground_truth_labelset,
            rows=min(len(self.ground_truth_labelset), 10),
            disabled=False)
        self.predict_labelset_selector = widgets.SelectMultiple(
            options=self.predict_labelset,
            value=self.predict_labelset,
            rows=min(len(self.predict_labelset), 10),
            disabled=False)
        self.split_label_dropdown = widgets.Dropdown(options=['True', 'False'], value='True')
        self.score_range_slider = widgets.FloatRangeSlider(
            value=[0, 1],
            min=0,
            max=1,
            step=0.01,
            description='confidence: ',
            disabled=False,
            continuous_update=False,
            orientation='horizontal',
            readout=True,
            readout_format='.2f',
        )
        if 'center_x' not in self.valid_columns:
            self.x_axis = 'label'
            self.y_axis = 'split_type'
            self.z_axis = 'constant'
        else:
            self.x_axis = 'center_x'
            self.y_axis = 'center_y'
            self.z_axis = 'area'
        self.w1 = widgets.Dropdown(options=self.valid_columns, value=self.x_axis)
        self.w2 = widgets.Dropdown(options=self.valid_columns, value=self.y_axis)
        self.w3 = widgets.Dropdown(options=self.valid_columns, value=self.z_axis)
        self.get_fig()

    def update_axes(self,x_axis, y_axis, s_axis):
        self.f.update_traces(self.get_trace())
        self.update_layout()

    def update_fig(self, value):
        scatter = self.f.data[0]
        scatter.selectedpoints = None
        self.score_range = self.score_range_slider.value
        self.x_axis = self.w1.value
        self.y_axis = self.w1.value
        self.z_axis = self.w1.value
        self.f.update_traces(self.get_trace())
        self.update_layout()

    def update_split_label(self, value):
        scatter = self.f.data[0]
        scatter.selectedpoints = None
        if self.split_label_dropdown.value == 'True':
            self.split_label = True
        else:
            self.split_label = False
        if self.w1.value == 'label' or self.w2.value == 'label':
            self.f.update_traces(self.get_trace())
            self.update_layout()

    def get_labelset_selector (self, add_p=True):
        labelset_selector = []
        ground_truth_selector = []
        predict_selector = []
        for label in self.ground_truth_labelset_selector.value:
            if label != 'none':
                ground_truth_selector.append(label)
        for label in self.predict_labelset_selector.value:
            if label != 'none' and add_p:
                predict_selector.append('P:' + label)
            if label != 'none' and not add_p and label not in labelset_selector:
                predict_selector.append(label)
        if add_p:
            ground_truth_selector.sort()
            predict_selector.sort()
            labelset_selector = ground_truth_selector + predict_selector
        else:
            labelset_selector = ground_truth_selector + predict_selector
            labelset_selector.sort()
        return labelset_selector

    def get_label_color(self, pdata):
        color_list = get_color_list(len(self.labelset))
        color_dict = {}
        for index, label in enumerate(self.labelset):
            if label[:2] != 'P:':
                color_dict[label] = color_list[index]
        for index, label in enumerate(self.labelset):
            if label[:2] == 'P:' and self.split_label:
                if label[2:] in color_dict:
                    color_dict[label] = color_dict[label[2:]]
                else:
                    color_dict[label] = color_list[index]
            elif label[:2] == 'P:' and not self.split_label:
                if label[2:] in color_dict:
                    color_dict[label] = complementary_color(color_dict[label[2:]])
                else:
                    color_dict[label] = color_list[index]
        return pdata['label'].map(color_dict)

    def get_valid_data(self, cur_data, columns, axis):
        label_xy_dict = {}
        label_s_dict = {}
        for index, label in enumerate(self.get_labelset_selector(add_p=False)):
            label_xy_dict[label] = label
            if self.split_label:
                label_xy_dict['P:' + label] = 'P:' + label
            else:
                label_xy_dict['P:' + label] = label
            label_s_dict[label] = index * 3 + 5
            label_s_dict['P:' + label] = index * 3 + 5
        split_dict = {'train': 1, 'val': 2, 'test': 3}
        if_predict_dict = {'True': 1, 'False': 2}
        if axis == 's':
            if columns == 'label':
                data = cur_data[columns].map(label_s_dict)
            elif columns == 'split_type':
                data = cur_data[columns].map(split_dict) * 6
            elif columns == 'if_predict':
                data = cur_data[columns].map(if_predict_dict) * 6
            elif columns == 'constant':
                data = cur_data[columns] + 6
            else:
                data = (cur_data[columns] - cur_data[columns].min() + 1) / (
                        cur_data[columns].max() - cur_data[columns].min() + 1) * 15 + 5
        else:
            if columns == 'label':
                data = cur_data[columns].map(label_xy_dict)
            else:
                data = cur_data[columns]
        return data

    def update_layout(self):
        x_axis = self.w1.value
        y_axis = self.w2.value
        categoryorder_x = 'array'
        if x_axis == 'label':
            if self.split_label:
                categoryarray_x = self.get_labelset_selector(add_p=True)
            else:
                categoryarray_x = self.get_labelset_selector(add_p=False)
        elif x_axis == 'split_type':
            categoryarray_x = ['train', 'val', 'test']
        else:
            categoryorder_x = 'trace'
            categoryarray_x = []

        categoryorder_y = 'array'
        if y_axis == 'label':
            if self.split_label:
                categoryarray_y = self.get_labelset_selector(add_p=True)
            else:
                categoryarray_y = self.get_labelset_selector(add_p=False)
        elif y_axis == 'split_type':
            categoryarray_y = ['train', 'val', 'test']
        else:
            categoryorder_y = 'trace'
            categoryarray_y = []

        if self.img_shape is not None and x_axis == 'center_x':
            x_range = (0, img_shape[1])
            x_autorange = False
        elif x_axis in ['label', 'split_type', 'if_predict']:
            x_autorange = True
            x_range = None
        else:
            data_min = self.pdata[x_axis].min()
            data_max = self.pdata[x_axis].max()
            x_range = (data_min - data_max * 0.1, data_max * 1.1)
            x_autorange = False

        if self.img_shape is not None and y_axis == 'center_y':
            y_range = (img_shape[0], 0)
            y_autorange = False
        elif y_axis in ['label', 'split_type', 'if_predict']:
            y_autorange = True
            y_range = None
        else:
            data_min = self.pdata[y_axis].min()
            data_max = self.pdata[y_axis].max()
            y_range = (data_min - data_max * 0.1, data_max * 1.1)
            y_autorange = False
        self.f.layout.xaxis.title = x_axis
        self.f.layout.xaxis.tickfont = dict(size=16)
        self.f.layout.xaxis.titlefont = dict(size=20)
        self.f.layout.xaxis.categoryorder = categoryorder_x
        self.f.layout.xaxis.categoryarray = categoryarray_x
        self.f.layout.xaxis.range = x_range
        self.f.layout.xaxis.autorange = x_autorange
        self.f.layout.yaxis.title = y_axis
        self.f.layout.yaxis.tickfont = dict(size=16)
        self.f.layout.yaxis.titlefont = dict(size=20)
        self.f.layout.yaxis.categoryorder = categoryorder_y
        self.f.layout.yaxis.categoryarray = categoryarray_y
        self.f.layout.yaxis.range = y_range
        self.f.layout.yaxis.autorange = y_autorange
        self.f.layout.width = 600
        self.f.layout.height = 600
        self.f.layout.margin = dict(l=20, r=20, b=20, t=20, pad=10)

    def get_trace(self):
        labelset_selector = self.get_labelset_selector(add_p=True)
        cur_data = self.pdata[self.pdata.label.isin(labelset_selector)]
        cur_data = cur_data[(cur_data.score <= self.score_range[1]) & (cur_data.score >= self.score_range[0]) &
                    (cur_data.if_predict == 'True') | (cur_data.if_predict == 'False')]
        cur_data.index = list(range(cur_data.shape[0]))
        self.cur_data = cur_data
        shape_dict = {'False': 'circle', 'True': 'star'}
        x_data = self.get_valid_data(cur_data, self.w1.value, 'x')
        y_data = self.get_valid_data(cur_data, self.w2.value, 'y')
        s_data = self.get_valid_data(cur_data, self.w3.value, 's')
        a = cur_data['area']
        trace = go.Scatter(x=x_data,
                           y=y_data,
                           marker=dict(size=s_data,
                                       opacity=0.6,
                                       color=self.get_label_color(cur_data), line_width=1, line_color='black',
                                       symbol=cur_data['if_predict'].map(shape_dict)),
                           mode='markers',
                           )
        return trace

    def get_fig(self):
        trace = self.get_trace()
        self.f = go.FigureWidget(data=[trace])
        self.update_layout()

    def selection(self, trace, points, selector):
        import time
        if len(self.ground_truth_labelset_selector.value) == 1 and self.ground_truth_labelset_selector.value[0] == 'none':
            selection_ground_truth = False
        else:
            selection_ground_truth = True
        point_inds = points.point_inds

        if len(point_inds) != 0:
            labelset_selector = self.get_labelset_selector()
            select_df = self.cur_data.loc[point_inds, :]
            if self.dataset_type in ['Detections', 'Polylines']:
                id_lst = []
                for id1, id2 in zip(select_df['img_idx'], select_df['label_idx']):
                    if id2 >= 0 and selection_ground_truth:
                        if self.dataset_type == 'Detections':
                            id_lst.append(self.fiftyone_dataset[self.sample_id_lst[id1]].ground_truth.detections[id2].id)
                        else:
                            id_lst.append(self.fiftyone_dataset[self.sample_id_lst[id1]].ground_truth.polylines[id2].id)
                    if id2 < 0 and not selection_ground_truth:
                        if self.dataset_type == 'Detections':
                            id_lst.append(self.fiftyone_dataset[self.sample_id_lst[id1]].predictions.detections[abs(id2) - 1].id)
                        else:
                            id_lst.append(self.fiftyone_dataset[self.sample_id_lst[id1]].predictions.polylines[abs(id2) - 1].id)
                if len(id_lst) != 0:
                    if selection_ground_truth:
                        dataview = self.fiftyone_dataset.to_patches("ground_truth").select(id_lst)
                    else:
                        dataview = self.fiftyone_dataset.to_patches("predictions").select(id_lst)
                    self.session.view = dataview
            else:
                id_lst = []
                for id1 in select_df['img_idx']:
                    id_lst.append(self.sample_id_lst[id1])
                id_lst = list(set(id_lst))
                if len(id_lst) != 0:
                    dataview = self.fiftyone_dataset.select(id_lst)
                    self.session.view = dataview
            time.sleep(1.5)
            self.session.refresh()

    def get_weight(self):
        axis_dropdowns = interactive(self.update_axes, x_axis=self.w1, y_axis=self.w2, s_axis=self.w3)
        self.ground_truth_labelset_selector.observe(self.update_fig, names='value')
        self.predict_labelset_selector.observe(self.update_fig, names='value')
        self.split_label_dropdown.observe(self.update_split_label, names='value')
        self.score_range_slider.observe(self.update_fig, names='value')
        scatter = self.f.data[0]
        scatter.on_selection(self.selection)
        return VBox((HBox(axis_dropdowns.children),
                     HBox((self.f, VBox([widgets.Label('ground_truth'), self.ground_truth_labelset_selector,
                                    widgets.Label('predict'), self.predict_labelset_selector,
                                    widgets.Label('split_label'), self.split_label_dropdown,
                                    self.score_range_slider],
                                   layout=Layout(justify_content='center'))))
                     ))
