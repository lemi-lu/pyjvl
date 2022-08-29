'''
Copyright (C) 2022 JABIL

'''
__all__ = ['notebook_full_width_display']


def notebook_full_width_display():
    from IPython.display import display, HTML
    return display(HTML("<style>.container { width:100% !important; }</style>"))
