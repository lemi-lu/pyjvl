'''
Copyright (C) 2022 JABIL

'''

import plotly.graph_objs as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
import time
from pyjvl.core.utilities.box import calc_box_iou, calc_rot_box_iou
from pyjvl.core.utilities.region import calc_polygon_iou
from pyjvl.core.integrations.fiftyone.utils import get_session
from IPython.display import display
from ipywidgets import Output, HBox, VBox, widgets, interactive, interact, Layout

__all__ = ['AnomalyConfusionUI', 'OverMissResultUI', 'AnomalyOverMissResultUI', 'SingleClassificationOverMissResultUI']


def get_slider(name, value=0.5, min_max=(0,1)):
    slider = widgets.FloatSlider(
    value=value,
    min=min_max[0],
    max=min_max[1],
    step=0.01,
    description=name,
    disabled=False,
    continuous_update=False,
    orientation='horizontal',
    readout=True,
    readout_format='.2f',
    )
    return slider

def package_tab(tab):
    out = widgets.Output()
    with out:
        display(tab)
    return out


class OverMissResultUI:
    def __init__(self, e):
        pd.set_option("display.max_columns", 100)
        self.e=e
        self.data_type = e.dataset.__class__.__name__
        assert self.data_type in ['ObjDetectionDataset', 'ObjDetectionOrientedDataset', 'InstanceSegmDataset',
                            'ClassificationDataset']
        self.fields = ['val', 'test']
        self.level = 'image_level'
        self.iou = 0.5
        self.labelset=e.labelset
        self.confidence_dict = self.e.get_confidence()
        self.widgets_list = []
        for label in self.labelset:
            temp = get_slider(label, self.confidence_dict[label])
            temp.observe(self.change_confidence)
            self.widgets_list.append(temp)

        self.split_selector = widgets.ToggleButtons(
            options=['Train', 'Val', 'Test', 'Val and Test'],
            description='split_type:',
            value = 'Val and Test',
            disabled=False,
            button_style='', # 'success', 'info', 'warning', 'danger' or ''
        )

        self.level_selector = widgets.ToggleButtons(
            options=['image level', 'count level', 'iou level'],
            value = 'image level',
            description='level:',
            disabled=False,
            button_style='', # 'success', 'info', 'warning', 'danger' or ''
        )

        self.add_button = widgets.Button(
            description='+',
            disabled=False,
            button_style='', # 'success', 'info', 'warning', 'danger' or ''
            tooltip='add score',
            layout=Layout(height='auto', width='60px'),
        )

        self.subtract_button = widgets.Button(
            description='-',
            disabled=False,
            button_style='', # 'success', 'info', 'warning', 'danger' or ''
            tooltip='subtract score',
            layout=Layout(height='auto', width='60px'),
        )
        self.split_selector.style.button_width = '92px'
        self.level_selector.style.button_width = '124px'
        self.total_confidence_widget = get_slider('scale', value = 0.01, min_max=(0.01,0.1))
        self.total_iou_widget = get_slider('iou')
        self.dropdown = widgets.Dropdown(options=self.labelset)
        self.dropdown_interact = interactive(self.change_label, x = self.dropdown)
        self.tab_show = interactive(self.change_tab)
        self.get_over_miss_dict()
        self.confidence_tab_show = interactive(self.get_confidence_tab)

    def get_over_miss_dict(self):
        self.miss_dict = {}
        self.over_dict = {}
        self.total_dict = {}

        if self.data_type == 'ObjDetectionDataset':
            annotation = 'boxes'
            calu_iou_function = calc_box_iou
        elif self.data_type == 'ObjDetectionOrientedDataset':
            annotation = 'rot_boxes'
            calu_iou_function = calc_rot_box_iou
        else:
            annotation = 'polygons'
            calu_iou_function = calc_polygon_iou
        
        for i in self.e.labelset:
            self.miss_dict[i] = np.zeros((101, 101))
            self.over_dict[i] = np.zeros((101, 101))
            self.total_dict[i] = 0
        for info in self.e.dataset.infos:
            if info.split_type not in self.fields:
                continue
            t_info = info.get_ground_truth_info()
            p_info = info.get_predict_info()
            for t_label, t_annotation in zip(t_info['labels'], t_info[annotation]):
                self.total_dict[t_label] += 1
                temp = np.ones((101, 101))
                for p_label, p_annotation, p_score in zip(p_info['labels'], p_info[annotation], p_info['scores']):
                    if p_label==t_label:
                        iou=calu_iou_function(t_annotation, p_annotation)
                        iou_local = int(iou*100)
                        score_local = int(p_score * 100)
                        temp[:iou_local,:score_local] = 0
                self.miss_dict[t_label] += temp

            for p_label, p_annotation, p_score in zip(p_info['labels'], p_info[annotation], p_info['scores']):
                temp = np.ones((101, 101))
                max_iou = 0
                for t_label, t_annotation in zip(t_info['labels'], t_info[annotation]):
                    if p_label==t_label:
                        iou=calu_iou_function(t_annotation, p_annotation)
                        max_iou = max(max_iou, iou)
                iou_local = int(max_iou*100)
                score_local = int(p_score * 100)
                temp[:iou_local,:score_local] = 0
                temp[:, score_local:] = 0
                self.over_dict[p_label] += temp

    def get_confidence_tab(self):
        output = {}
        for i in self.confidence_dict.keys():
            confidence = self.confidence_dict[i]
            self.e.conf_dict[i] = confidence
            conf_local = int(confidence * 100)
            iou_local = int(self.iou * 100)
            output[i] = {'Confidence':confidence, 'Miss':self.miss_dict[i][iou_local][conf_local], 'Over':self.over_dict[i][iou_local][conf_local], 'Total':self.total_dict[i]}
        output_tab = pd.DataFrame(output)
        output_tab.loc['Confidence',:] = output_tab.loc['Confidence',:].map(lambda x:format(x,'.2f'))
        output_tab.loc['Miss',:] = output_tab.loc['Miss',:].map(lambda x:format(int(x),'>10'))
        output_tab.loc['Over',:] = output_tab.loc['Over',:].map(lambda x:format(int(x),'>10'))
        output_tab.loc['Total',:] = output_tab.loc['Total',:].map(lambda x:format(int(x),'>10'))
        confidence_tab = package_tab(output_tab)
        display(confidence_tab)

    def change_tab(self):
        tab = self.e.get_over_miss_result(self.fields, confidence=self.confidence_dict, iou=self.iou, level=self.level)
        tab = package_tab(tab)
        display(tab)

    def change_label(self, x):
        display(self.widgets_list[self.labelset.index(x)])

    def change_confidence(self, x):
        if x['name'] == '_property_lock' and len(x['new'])!=0:
            name = x['owner'].description
            self.confidence_dict[name] = x['new']['value']
            self.tab_show.update()
            self.confidence_tab_show.update()

    def change_iou(self, x):
        if x['name'] == 'value':
            self.iou = self.total_iou_widget.value
            self.tab_show.update()
            self.confidence_tab_show.update()

    def change_split(self, x):
        if x['name'] == 'label':
            if x['new'] != 'Val and Test':
                self.fields =  x['new'].lower()
            else:
                self.fields = ['test', 'val']
            self.get_over_miss_dict()
            self.tab_show.update()
            self.confidence_tab_show.update()

    def change_level(self, x):
        if x['name'] == 'label':
            if x['new'] == 'image level':
                self.level = 'image_level'
            elif x['new'] == 'count level':
                self.level = 'obj_count'
            else:
                self.level = 'obj_iou'
            self.tab_show.update()

    def add_conf(self, x):
        for label in self.confidence_dict.keys():
            new_value = min(self.confidence_dict[label] + self.total_confidence_widget.value, 1)
            self.widgets_list[self.labelset.index(label)].value = new_value
            self.confidence_dict[label] = new_value
        self.tab_show.update()
        self.confidence_tab_show.update()

    def sub_conf(self, x):
        for label in self.confidence_dict.keys():
            new_value = max(self.confidence_dict[label] - self.total_confidence_widget.value, 0)
            self.widgets_list[self.labelset.index(label)].value = new_value
            self.confidence_dict[label] = new_value
        self.tab_show.update()
        self.confidence_tab_show.update()

    def show_over_miss_result(self):
        self.total_iou_widget.observe(self.change_iou)
        self.split_selector.observe(self.change_split)
        self.level_selector.observe(self.change_level)
        self.add_button.on_click(self.add_conf)
        self.subtract_button.on_click(self.sub_conf)

        part1 = HBox([self.total_confidence_widget, self.add_button, self.subtract_button])
        part2 = VBox([self.split_selector, self.level_selector, self.total_iou_widget, part1, self.dropdown_interact])
        part3 = HBox([part2, self.tab_show])
        return VBox([self.confidence_tab_show, part3])


class SingleClassificationOverMissResultUI(OverMissResultUI):
    def __init__(self, e):
        super().__init__(e)

    def get_over_miss_dict(self):
        self.miss_dict = {}
        self.over_dict = {}
        self.total_dict = {}
        for i in self.e.labelset:
            self.miss_dict[i] = np.zeros(101)
            self.over_dict[i] = np.zeros(101)
            self.total_dict[i] = 0
        for info in self.e.dataset.infos:
            if info.split_type not in self.fields:
                continue
            t_info = info.get_ground_truth_info()
            p_info = info.get_predict_info()
            for t_label in t_info['labels']:
                self.total_dict[t_label] += 1
                temp = np.zeros(101)
                for p_label, p_score in zip(p_info['labels'], p_info['scores']):
                    if p_label==t_label:
                        score_local = int(p_score * 100)
                        temp[score_local:] = 1
                self.miss_dict[t_label] += temp

            for p_label, p_score in zip(p_info['labels'], p_info['scores']):
                temp = np.zeros(101)
                for t_label in t_info['labels']:
                    if p_label!=t_label:
                        score_local = int(p_score * 100)
                        temp[:score_local] = 1
                self.over_dict[p_label] += temp

    def get_confidence_tab(self):
        output = {}
        for i in self.confidence_dict.keys():
            confidence = self.confidence_dict[i]
            conf_local = int(confidence * 100)
            output[i] = {'Confidence':confidence, 'Miss':self.miss_dict[i][conf_local], 'Over':self.over_dict[i][conf_local], 'Total':self.total_dict[i]}
        output_tab = pd.DataFrame(output)
        output_tab.loc['Confidence',:] = output_tab.loc['Confidence',:].map(lambda x:format(x,'.2f'))
        output_tab.loc['Miss',:] = output_tab.loc['Miss',:].map(lambda x:format(int(x),'>10'))
        output_tab.loc['Over',:] = output_tab.loc['Over',:].map(lambda x:format(int(x),'>10'))
        output_tab.loc['Total',:] = output_tab.loc['Total',:].map(lambda x:format(int(x),'>10'))
        confidence_tab = package_tab(output_tab)
        display(confidence_tab)

    def change_tab(self):
        tab = self.e.get_over_miss_result(self.fields, confidence=self.confidence_dict)
        tab = package_tab(tab)
        display(tab)

    def add_conf(self, x):
        for label in self.confidence_dict.keys():
            if label not in ['OK', 'good']:
                new_value = min(self.confidence_dict[label] + self.total_confidence_widget.value, 1)
            else:
                new_value = max(self.confidence_dict[label] - self.total_confidence_widget.value, 0)
            self.widgets_list[self.labelset.index(label)].value = new_value
            self.confidence_dict[label] = new_value
        self.tab_show.update()
        self.confidence_tab_show.update()

    def sub_conf(self, x):
        for label in self.confidence_dict.keys():
            if label not in ['OK', 'good']:
                new_value = max(self.confidence_dict[label] - self.total_confidence_widget.value, 0)
            else:
                new_value = min(self.confidence_dict[label] + self.total_confidence_widget.value, 1)
            self.widgets_list[self.labelset.index(label)].value = new_value
            self.confidence_dict[label] = new_value
        self.tab_show.update()
        self.confidence_tab_show.update()

    def show_over_miss_result(self):
        self.split_selector.observe(self.change_split)
        self.add_button.on_click(self.add_conf)
        self.subtract_button.on_click(self.sub_conf)

        part1 = HBox([self.total_confidence_widget, self.add_button, self.subtract_button])
        part2 = VBox([self.split_selector, part1, self.dropdown_interact])
        part3 = HBox([part2, self.tab_show])
        return VBox([self.confidence_tab_show, part3])


class AnomalyConfusionUI:
    def __init__(self, e):
        self.e = e
        self.first_show=True
        self.cur_field='all'
        self.update_value=False
        self.out = Output()
        self.OK_index = {}
        self.NG_index = {}
        self.start_conf = 0.4
        self.end_conf = 0.6
        self.split_selector = widgets.Dropdown(
            options=['all', 'train', 'val', 'test', 'test and val'],
            value='all',
            description='Split type:',
            disabled=False,
        )

        self.slider = widgets.FloatRangeSlider(
            value=[self.start_conf, self.end_conf],
            min=0,
            max=1,
            step=0.01,
            description='confidence:',
            disabled=False,
            continuous_update=False,
            orientation='horizontal',
            readout=True,
            readout_format='.2f',
        )
        self.fig = make_subplots(rows=1, cols=2, column_widths=[0.58,0.42])
        self.fig = go.FigureWidget(self.fig)
        self.id_dict = {}
        for sample in self.e.segment_eval.session.dataset:
            self.id_dict[sample.index]=sample.id

    def handle_click(self, trace, points, state):
        pred=points.xs[0]
        true=points.ys[0]
        select_index = []
        start_local = int(self.start_conf*100)
        end_local = int(self.end_conf*100)
        if pred=='good' and true =='good':
            for i in self.OK_index.keys():
                if i<= start_local:
                    select_index = select_index + self.OK_index[i]
        elif pred == 'inter' and true == 'good':
            for i in self.OK_index.keys():
                if i> start_local and i <= end_local:
                    select_index = select_index + self.OK_index[i]
        elif pred == 'bad' and true == 'good':
            for i in self.OK_index.keys():
                if i > end_local:
                    select_index = select_index + self.OK_index[i]
        elif pred=='good' and true =='bad':
            for i in self.NG_index.keys():
                if i<= start_local:
                    select_index = select_index + self.NG_index[i]
        elif pred == 'inter' and true == 'bad':
            for i in self.NG_index.keys():
                if i> start_local and i <= end_local:
                    select_index = select_index + self.NG_index[i]
        elif pred == 'bad' and true == 'bad':
            for i in self.NG_index.keys():
                if i > end_local:
                    select_index = select_index + self.NG_index[i]
        else:
            raise ValueError('Unknow Error!')
        id_index = [self.id_dict[i] for i in select_index]
        session = get_session()
        session.view = self.e.segment_eval.session.dataset.select(id_index)
        time.sleep(1.5)
        session.refresh()

    def get_trace1(self, conf_list, OK_bin, NG_bin, max_conunt, start_conf, end_conf):
        t1 = go.Scatter(
            x=conf_list,
            y=OK_bin,
            name='OK',
            fill='tozeroy',
            fillcolor = 'rgba(222, 66, 66, 0.5)',
            mode='lines',
            line = {'width':0},
            opacity = 0.5,
        )

        t2 = go.Scatter(
            x=conf_list,
            y=NG_bin,
            fill = 'tozeroy',
            name='NG',
            fillcolor = 'rgba(66, 66, 222, 0.5)',
            mode = 'lines',
            line = {'width':0},
            opacity = 0.5,
        )

        t3 = go.Scatter(
            x=[start_conf, start_conf],
            y=[0, max_conunt],
            name='',
            mode = 'lines',
            line = {'color':'#444444'},
            opacity = 0.5,
            showlegend=False,
            hoverinfo = 'none',
        )

        t4 = go.Scatter(
            x=[end_conf, end_conf],
            y=[0, max_conunt],
            name='',
            mode = 'lines',
            line = {'color':'#444444'},
            opacity = 0.5,
            showlegend=False,
            hoverinfo = 'none',
        )
        trace_tuple = (t1, t2, t3, t4)
        return trace_tuple

    def get_trace2(self, mat):
        trace2 = go.Heatmap(
                showlegend=False,
                name='confusion_matrix',
                x=['good','inter','bad'],
                y=['bad', 'good'],
                z=mat,
                text = mat,
                texttemplate = "%{text}",
                textfont = {'size':20},
                colorbar={'len': 1, 'lenmode': 'fraction'},
                colorscale= [[0.0, 'rgb(255,245,235)'], [0.125, 'rgb(254,230,206)'], [0.25,
                            'rgb(253,208,162)'], [0.375, 'rgb(253,174,107)'], [0.5,
                            'rgb(253,141,60)'], [0.625, 'rgb(241,105,19)'], [0.75,
                            'rgb(217,72,1)'], [0.875, 'rgb(166,54,3)'], [1.0,
                            'rgb(127,39,4)']],
                hovertemplate='<b>count: %{z}</b><br>truth: %{y}<br>predicted: %{x}<extra></extra>',
                type='heatmap',
            )
        return trace2

    def get_fig(self, x, y):
        OK_bin = np.zeros(101)
        NG_bin = np.zeros(101)
        TP_bin = np.zeros(101)
        FN_bin = np.zeros(101)
        FP_bin = np.zeros(101)
        TN_bin = np.zeros(101)
        if x != self.cur_field:
            self.first_show = True
            self.cur_field = x
        if x =='all':
            fields = ['train', 'test', 'val']
        elif x == 'test and val':
            fields = ['test', 'val']
        else:
            fields = [x]

        self.OK_index = {}
        self.NG_index = {}
        for index, info in enumerate(self.e.classes_eval.dataset.infos):
            if info.split_type in fields:
                g_info=info.get_ground_truth_info()
                p_info=info.get_predict_info()
                true = g_info['labels'][0]
                bad_local = int(p_info['scores'][1]//0.01)

                if bad_local not in self.OK_index:
                    self.OK_index[bad_local] = []

                if bad_local not in self.NG_index:
                    self.NG_index[bad_local] = []

                if true == 'good':
                    OK_bin[bad_local] += 1
                    TP_bin[bad_local:] += 1
                    FP_bin[:bad_local] += 1
                    self.OK_index[bad_local].append(index)
                else:
                    NG_bin[bad_local] += 1
                    TN_bin[:bad_local] += 1
                    FN_bin[bad_local:] += 1
                    self.NG_index[bad_local].append(index)

        OK_cum_bin = np.cumsum(OK_bin[::-1])[::-1]
        NG_cum_bin = np.cumsum(NG_bin)
        x_min = np.where(OK_cum_bin == np.sum(OK_bin))[0][-1].item()/100
        x_max = np.where(NG_cum_bin == np.sum(NG_bin))[0][0].item()/100
        x_min = max(min(x_max, x_min), 0)
        x_max = min(max(x_max, x_min), 1)
        if x_max == x_min:
            x_max = 1
            x_min = 0
        if self.first_show:
            self.update_value = True
            self.slider.min = 0
            self.slider.max = x_max
            self.slider.min = x_min
            start_conf = max(0.1, (x_max+x_min)/2 - 0.1)
            end_conf = min((x_max+x_min)/2 + 0.1, 0.9)
            self.slider.value = [start_conf, end_conf]
            self.first_show = False
            self.update_value = False
        else:
            start_conf = self.slider.value[0]
            end_conf = self.slider.value[1]
        self.start_conf = start_conf
        self.end_conf = end_conf
        OK_bin = OK_cum_bin
        NG_bin = NG_cum_bin
        conf_list = np.arange(101)/100
        max_conunt = max(np.max(OK_bin).item(), np.max(NG_bin).item())

        start = int(start_conf * 100)
        end = int(end_conf * 100)
        inter_OK = FP_bin[start] - FP_bin[end]
        inter_NG = FN_bin[end] - FN_bin[start]
        mat = np.array([[FN_bin[start], inter_NG, TN_bin[end]], [TP_bin[start], inter_OK, FP_bin[end]]])
        mat = mat.astype('uint16')

        self.fig.data = None
        traces1 = self.get_trace1(conf_list, OK_bin, NG_bin, max_conunt, start_conf, end_conf)
        trace2 = self.get_trace2(mat)
        for trace1 in traces1:
            self.fig.add_trace(trace1, row=1, col=1)

        self.fig.add_trace(trace2, row=1, col=2)
        self.fig.update_layout(
            xaxis=dict(title="Confidence", nticks=int((end_conf - start_conf) * 100 // 2), range=(0,1)),
            yaxis=dict(title="Count", range=(0,max_conunt)),
            width=900,
            height=360,
            template="ggplot2",
            legend=dict(
                x=0.38,
                y=1.12,
                bgcolor='rgba(0,0,0,0)',
                itemclick=False,
                itemdoubleclick=False,
                orientation='h',
            ),
            margin = dict(l=10, r=10, b=20, t=20, pad=0),
        )
        if x_max == 0:
            x_max =1
        self.fig.update_xaxes(range=[x_min, x_max], row=1, col=1)
        self.fig.data[4].on_click(self.out.capture(clear_output=True)(self.handle_click))
        return self.fig

    def show_confusion_tab(self, x, y):
        if self.update_value:
            return
        fig = self.get_fig(x, y)
        self.e.confidence_low = self.slider.value[0]
        self.e.confidence_high = self.slider.value[1]
        display(fig)
        return

    def get_weight(self,):
        ui = VBox([self.split_selector, self.slider])
        fig = interactive(self.show_confusion_tab, x=self.split_selector, y=self.slider)
        b1 = HBox([self.split_selector, self.slider])
        b2 = HBox([self.fig, self.out])
        output = VBox([b1, b2])
        self.get_fig(x=self.split_selector.value, y=self.slider.value)
        self.e.confidence_low = self.slider.value[0]
        self.e.confidence_high = self.slider.value[1]
        return output


class AnomalyOverMissResultUI(OverMissResultUI):
    def __init__(self, e):
        super().__init__(e)
    
    def get_confidence_tab(self):
        output = {}
        for i in self.confidence_dict.keys():
            confidence = self.confidence_dict[i]
            self.e.conf_dict[i] = confidence
            conf_local = int(confidence * 100)
            iou_local = int(self.iou * 100)
            output[i] = {'Confidence':confidence, 'Miss':self.miss_dict[i][iou_local][conf_local], 'Over':self.over_dict[i][iou_local][conf_local], 'Total':self.total_dict[i]}
        output_tab = pd.DataFrame(output)
        output_tab.loc['Confidence',:] = output_tab.loc['Confidence',:].map(lambda x:format(x,'.2f'))
        output_tab.loc['Miss',:] = output_tab.loc['Miss',:].map(lambda x:format(int(x),'>10'))
        output_tab.loc['Over',:] = output_tab.loc['Over',:].map(lambda x:format(int(x),'>10'))
        output_tab.loc['Total',:] = output_tab.loc['Total',:].map(lambda x:format(int(x),'>10'))
        confidence_tab = package_tab(output_tab.T)
        display(confidence_tab)

    def show_over_miss_result(self):
        self.split_selector.observe(self.change_split)
        self.add_button.on_click(self.add_conf)
        self.subtract_button.on_click(self.sub_conf)

        part1 = HBox([self.total_confidence_widget, self.add_button, self.subtract_button])
        part2 = VBox([self.split_selector, part1, self.dropdown_interact])
        part3 = HBox([part2, self.tab_show])
        return VBox([self.confidence_tab_show, part3])
