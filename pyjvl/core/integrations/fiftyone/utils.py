'''
Copyright (C) 2022 JABIL

'''

from pyjvl.core.utilities.color import *

__all__ = ['set_fiftyone_url', 'get_session', 'get_session_info', 'delete_all_fiftyone_dataset',
           'show_fiftyone_dataset', 'get_interactive_tab']

session = None
session_info = ''


def set_fiftyone_url(host='localhost', port=5151):
    import fiftyone as fo
    global session
    global session_info
    session = fo.launch_app(dataset=None, address=host, port=port, auto=False)
    session_info = f'Dataset URL: http://{host}:{port}/'
    print(session_info)


def get_session():
    if session is not None:
        return session
    raise ValueError('session is not setting, please run set_fiftyone_url() to set')


def get_session_info():
    return session_info


def delete_all_fiftyone_dataset():
    import fiftyone as fo
    for dataset_name in fo.list_datasets():
        fo.delete_dataset(dataset_name)


def show_fiftyone_dataset(fiftyone_dataset, new):
    global session
    global session_info
    session = get_session()
    session.dataset = fiftyone_dataset
    if new:
        session.show()
    else:
        print('''
                If fiftyone window is not displayed, 
                please click the link below to open it in a new window, 
                or specify new=True to display it in jupyter
                ''')
        print(get_session_info())


def get_interactive_tab(label_set, pd_data, img_shape=None):
    import plotly.graph_objs as go
    from ipywidgets import interactive, HBox, VBox, widgets, Layout

    def get_valid_data(pd_data, columns, axis):
        label_dict = {}
        for index, label in enumerate(label_set):
            label_dict[label] = index
        split_dict = {'train': 1, 'val': 2, 'test': 3}
        if_predict_dict = {'True': 1, 'False': 2}
        if axis == 's':
            if columns == 'label':
                data = pd_data[columns].map(label_dict)
            elif columns == 'split_type':
                data = pd_data[columns].map(split_dict) * 6
            elif columns == 'if_predict':
                data = pd_data[columns].map(if_predict_dict) * 6
            elif columns == 'constant':
                data = pd_data[columns] + 6
            else:
                data = (pd_data[columns] - pd_data[columns].min()) / pd_data[columns].max() * 15 + 5
        else:
            data = pd_data[columns]
        return data

    def get_label_color(pd_data):
        color_list = get_color_list(len(label_set))
        color_dict = {}
        for index, label in enumerate(label_set):
            if label[:2] != 'p_':
                color_dict[label] = color_list[index]
        for index, label in enumerate(label_set):
            if label[:2] == 'p_':
                color_dict[label] = color_dict[label[2:]]
        return pd_data['label'].map(color_dict)

    def set_range(fig, x_axis, y_axis):
        if img_shape is not None and x_axis == 'center_x':
            fig.layout.xaxis.range = (0, img_shape[1])
        elif x_axis in ['label', 'split_type', 'if_predict']:
            fig.layout.xaxis.autorange = True
        else:
            data_min = pd_data[x_axis].min()
            data_max = pd_data[x_axis].max()
            fig.layout.xaxis.range = (data_min - data_max * 0.1, data_max * 1.1)

        if img_shape is not None and y_axis == 'center_y':
            fig.layout.yaxis.range = (img_shape[0], 0)
        elif y_axis in ['label', 'split_type', 'if_predict']:
            fig.layout.yaxis.autorange = True
        else:
            data_min = pd_data[y_axis].min()
            data_max = pd_data[y_axis].max()
            fig.layout.yaxis.range = (data_min - data_max * 0.1, data_max * 1.1)

    def get_trace(pd_data, x, y, s):
        shape_dict = {'False': 'circle', 'True': 'star'}
        trace = go.Scatter(x=get_valid_data(pd_data, x, 'x'),
                           y=get_valid_data(pd_data, y, 'y'),
                           marker=dict(size=get_valid_data(pd_data, s, 's'),
                                       opacity=0.6,
                                       color=get_label_color(pd_data), line_width=1, line_color='black',
                                       symbol=pd_data['if_predict'].map(shape_dict)),
                           mode='markers',
                           )
        return trace

    def get_figure(pd_data, x, y, s):
        trace = get_trace(pd_data, x, y, s)
        layout = dict(xaxis=dict(title=x, tickfont=dict(size=16), titlefont=dict(size=20)),
                      yaxis=dict(title=y, tickfont=dict(size=16), titlefont=dict(size=20)),
                      height=600, margin=dict(l=20, r=20, b=20, t=20, pad=10),
                      )
        fig = go.FigureWidget(data=[trace], layout=layout)
        set_range(fig, x, y)
        return fig

    def update_axes(x_axis, y_axis, s_axis):
        cur_data = pd_data[pd_data.label.isin(labelset_selector.value)]
        cur_data.index = list(range(cur_data.shape[0]))
        scatter.x = get_valid_data(cur_data, x_axis, 'x')
        scatter.y = get_valid_data(cur_data, y_axis, 'y')
        set_range(f, x_axis, y_axis)
        scatter.marker['size'] = get_valid_data(cur_data, s_axis, 's')
        with f.batch_update():
            f.layout.xaxis.title = x_axis
            f.layout.yaxis.title = y_axis
        f.layout.xaxis.tickfont = dict(size=16)
        f.layout.xaxis.titlefont = dict(size=20)
        f.layout.yaxis.tickfont = dict(size=16)
        f.layout.yaxis.titlefont = dict(size=20)

    def update_select(message):
        scatter.selectedpoints = None
        label_list = message['new']
        cur_data = pd_data[pd_data.label.isin(label_list)]
        f.update_traces(get_trace(cur_data, w1.value, w2.value, w3.value))
        f.layout.xaxis.tickfont = dict(size=16)
        f.layout.xaxis.titlefont = dict(size=20)
        f.layout.yaxis.tickfont = dict(size=16)
        f.layout.yaxis.titlefont = dict(size=20)

    def selection(trace, points, selector):
        point_inds = points.point_inds
        select_df = None
        cur_data = pd_data[pd_data.label.isin(labelset_selector.value)]
        cur_data.index = list(range(cur_data.shape[0]))
        if len(point_inds) != 0:
            select_df = cur_data.loc[point_inds, :]
        if select_df is not None:
            if dataset_type in ['Detections', 'Polylines']:
                id_lst = []
                for id1, id2 in zip(select_df['img_idx'], select_df['label_idx']):
                    if id2 != -1:
                        if dataset_type == 'Detections':
                            id_lst.append(fiftyone_dataset[sample_id_lst[id1]].ground_truth.detections[id2].id)
                        else:
                            id_lst.append(fiftyone_dataset[sample_id_lst[id1]].ground_truth.polylines[id2].id)
                if len(id_lst) != 0:
                    dataview = fiftyone_dataset.to_patches("ground_truth").select(id_lst)
                    session.view = dataview
            else:
                id_lst = []
                for id1 in select_df['img_idx']:
                    id_lst.append(sample_id_lst[id1])
                if len(id_lst) != 0:
                    dataview = fiftyone_dataset.select(id_lst)
                    session.view = dataview

    sample_id_lst = []
    session = get_session()
    fiftyone_dataset = session.dataset
    for index, sample in enumerate(fiftyone_dataset):
        sample_id_lst.append(sample.id)
    dataset_type = fiftyone_dataset[sample_id_lst[0]].ground_truth.__class__.__name__
    f = get_figure(pd_data, 'label', 'split_type', 'constant')
    valid_columns = [i for i in pd_data.columns if i not in ['img_idx', 'label_idx']]
    w1 = widgets.Dropdown(options=valid_columns, value='label')
    w2 = widgets.Dropdown(options=valid_columns, value='split_type')
    w3 = widgets.Dropdown(options=valid_columns, value='constant')
    axis_dropdowns = interactive(update_axes, x_axis=w1, y_axis=w2, s_axis=w3)
    labelset_selector = widgets.SelectMultiple(
        options=label_set,
        value=label_set,
        rows=min(len(label_set), 20),
        disabled=False)
    labelset_selector.observe(update_select, names='value')
    scatter = f.data[0]
    scatter.on_selection(selection)
    return VBox((HBox(axis_dropdowns.children),
                 HBox((f, VBox([labelset_selector], layout=Layout(justify_content='center'))))
                 ))
