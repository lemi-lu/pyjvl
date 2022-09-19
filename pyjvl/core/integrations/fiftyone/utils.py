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
        for index, label in enumerate(get_labelset_selector()):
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
        fig = go.FigureWidget(data=[trace])
        update_layout(fig, x, y)
        return fig

    def update_axes(x_axis, y_axis, s_axis):
        labelset_selector = get_labelset_selector()
        cur_data = pd_data[pd_data.label.isin(labelset_selector)]
        cur_data.index = list(range(cur_data.shape[0]))
        f.update_traces(get_trace(cur_data, x_axis, y_axis, s_axis))
        update_layout(f, w1.value, w2.value)

    def update_select(message):
        scatter.selectedpoints = None
        label_list = get_labelset_selector()
        cur_data = pd_data[pd_data.label.isin(label_list)]
        f.update_traces(get_trace(cur_data, w1.value, w2.value, w3.value))
        update_layout(f, w1.value, w2.value)

    def update_layout(fig, x_axis, y_axis):
        categoryorder_x = 'array'
        if x_axis == 'label':
            categoryarray_x = get_labelset_selector()
        elif x_axis == 'split_type':
            categoryarray_x = ['train', 'val', 'test']
        else:
            categoryorder_x = 'trace'
            categoryarray_x = []

        categoryorder_y = 'array'
        if y_axis == 'label':
            categoryarray_y = get_labelset_selector()
        elif y_axis == 'split_type':
            categoryarray_y = ['train', 'val', 'test']
        else:
            categoryorder_y = 'trace'
            categoryarray_y = []

        if img_shape is not None and x_axis == 'center_x':
            x_range = (0, img_shape[1])
            x_autorange = False
        elif x_axis in ['label', 'split_type', 'if_predict']:
            x_autorange = True
            x_range = None
        else:
            data_min = pd_data[x_axis].min()
            data_max = pd_data[x_axis].max()
            x_range = (data_min - data_max * 0.1, data_max * 1.1)
            x_autorange = False

        if img_shape is not None and y_axis == 'center_y':
            y_range = (img_shape[0], 0)
            y_autorange = False
        elif y_axis in ['label', 'split_type', 'if_predict']:
            y_autorange = True
            y_range = None
        else:
            data_min = pd_data[y_axis].min()
            data_max = pd_data[y_axis].max()
            y_range = (data_min - data_max * 0.1, data_max * 1.1)
            y_autorange = False

        fig.update_layout(
            xaxis=dict(
                title=x_axis,
                tickfont=dict(size=16),
                titlefont=dict(size=20),
                showgrid=True,
                categoryorder=categoryorder_x,
                categoryarray=categoryarray_x,
                range=x_range,
                autorange=x_autorange
            ),
            yaxis=dict(
                title=y_axis,
                tickfont=dict(size=16),
                titlefont=dict(size=20),
                showgrid=True,
                categoryorder=categoryorder_y,
                categoryarray=categoryarray_y,
                range=y_range,
                autorange=y_autorange
            ),
            width=600, height=600,
            showlegend=False,
            margin=dict(l=20, r=20, b=20, t=20, pad=10),
        )

    def get_labelset_selector():
        labelset_selector = []
        for label in ground_truth_labelset_selector.value:
            if label != 'none':
                labelset_selector.append(label)
        for label in predict_labelset_selector.value:
            if label != 'none':
                labelset_selector.append('p_' + label)
        return labelset_selector

    def selection(trace, points, selector):
        point_inds = points.point_inds
        select_df = None
        labelset_selector = get_labelset_selector()
        cur_data = pd_data[pd_data.label.isin(labelset_selector)]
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

    ground_truth_label_set = ['none']
    predict_label_set = ['none']
    for label in label_set:
        if not label.startswith('p_'):
            ground_truth_label_set.append(label)
    for label in label_set:
        if label.startswith('p_'):
            predict_label_set.append(label[2:])

    valid_columns = [i for i in pd_data.columns if i not in ['img_idx', 'label_idx']]
    ground_truth_labelset_selector = widgets.SelectMultiple(
        options=ground_truth_label_set,
        value=ground_truth_label_set,
        rows=min(len(ground_truth_label_set), 10),
        disabled=False)
    predict_labelset_selector = widgets.SelectMultiple(
        options=predict_label_set,
        value=predict_label_set,
        rows=min(len(predict_label_set), 10),
        disabled=False)

    if 'center_x' not in valid_columns:
        f = get_figure(pd_data, 'label', 'split_type', 'constant')
        w1 = widgets.Dropdown(options=valid_columns, value='label')
        w2 = widgets.Dropdown(options=valid_columns, value='split_type')
        w3 = widgets.Dropdown(options=valid_columns, value='constant')
    else:
        f = get_figure(pd_data, 'center_x', 'center_y', 'area')
        w1 = widgets.Dropdown(options=valid_columns, value='center_x')
        w2 = widgets.Dropdown(options=valid_columns, value='center_y')
        w3 = widgets.Dropdown(options=valid_columns, value='area')

    axis_dropdowns = interactive(update_axes, x_axis=w1, y_axis=w2, s_axis=w3)
    ground_truth_labelset_selector.observe(update_select, names='value')
    predict_labelset_selector.observe(update_select, names='value')
    scatter = f.data[0]
    scatter.on_selection(selection)
    return VBox((HBox(axis_dropdowns.children),
                 HBox((f, VBox([widgets.Label('ground_truth'), ground_truth_labelset_selector,
                                widgets.Label('predict'), predict_labelset_selector],
                               layout=Layout(justify_content='center'))))
                 ))
