'''
Copyright (C) 2022 JABIL

'''

from pyjvl.core.utilities.color import *
from .ui import *

__all__ = ['set_fiftyone_url', 'get_session', 'get_session_info', 'delete_all_fiftyone_dataset', 'list_all_dataset',
           'show_fiftyone_dataset', 'get_interactive_tab', 'delete_fiftyone_dataset_by_name', 'load_fiftyone_dataset_by_name']

session = None
session_info = ''


def set_fiftyone_url(host='localhost', port=5151):
    '''
    set fiftyone session with host and port
    '''
    import fiftyone as fo
    global session
    global session_info
    session = fo.launch_app(dataset=None, address=host, port=port, auto=False)
    session_info = f'Dataset URL: http://{host}:{port}/'
    return session_info


def get_session():
    if session is not None:
        return session
    raise ValueError('session is not setting, please run set_fiftyone_url() to set')


def get_session_info():
    return session_info

def list_all_dataset():
    import fiftyone as fo
    return fo.list_datasets()

def delete_all_fiftyone_dataset():
    import fiftyone as fo
    for dataset_name in fo.list_datasets():
        fo.delete_dataset(dataset_name)
    if get_session_info!='':
        session = get_session()
        session.refresh()

def delete_fiftyone_dataset_by_name(name):
    import fiftyone as fo
    fo.delete_dataset(name)
    if get_session_info!='':
        session = get_session()
        session.refresh()

def load_fiftyone_dataset_by_name(name):
    import fiftyone as fo
    dataset = fo.load_dataset(name)
    return dataset

def show_fiftyone_dataset(fiftyone_dataset, in_jupyter=False):
    '''
    Displays A fiftyone dataset,
    which is displayed in jupyter if the in_jupyter is True
    otherwise A link will display that you can open in your browser
    '''
    global session
    global session_info
    session = get_session()
    session.dataset = fiftyone_dataset
    session.view = None
    if in_jupyter:
        session.show()
    else:
        print('''
                If fiftyone window is not displayed, 
                please click the link below to open it in a new window, 
                or specify in_jupyter=True to display it in jupyter
                ''')
        print(get_session_info())


def get_interactive_tab(labelset, pdata, img_shape=None):
    '''
    The axis of X, Y, and point size supports selected by the dropdown box.
    The checkbox supports the selection of predicted and ground truth categories.
    The same category will be represented by the same color.
    Using the selection tool, the selected points can be displayed instantly in FiftyOne.
    split_label: The label axis will distinguish between prediction and ground truth
    score_range: Determine the confidence range of the forecast information
    '''
    session = get_session()
    UI = InteractiveChart(session, labelset, pdata, img_shape=None)
    return UI.get_weight()
