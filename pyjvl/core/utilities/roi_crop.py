'''
Copyright (C) 2022 JABIL

'''

__all__ = ['perspective']


def perspective(img, rot_box):
    centre_x, centre_y, width, height, angle = rot_box
    roi_img = img[int(centre_y - height/2):int(centre_y + height/2), int(centre_x - width/2):int(centre_x + width/2)]

    return roi_img
