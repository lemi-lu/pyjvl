'''
Copyright (C) 2022 JABIL

'''

__all__ = ['set_fiftyone_url', 'get_session', 'delete_all_fiftyone_dataset']

session = None

def set_fiftyone_url(host='localhost', port=5151):
    import fiftyone as fo
    global session
    session = fo.launch_app(dataset=None, address=host, port=port, auto=False)
    return session


def get_session():
    if session is not None:
        return session
    raise ValueError('session is not setting, please run set_fiftyone_url() to set')


def delete_all_fiftyone_dataset():
    import fiftyone as fo
    for dataset_name in fo.list_datasets():
        fo.delete_dataset(dataset_name)
