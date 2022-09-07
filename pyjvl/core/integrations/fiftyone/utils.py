'''
Copyright (C) 2022 JABIL

'''

__all__ = ['set_fiftyone_url', 'get_session', 'get_session_info', 'delete_all_fiftyone_dataset']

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
