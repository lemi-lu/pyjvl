"""
Copyright (C) 2022 JABIL

"""
from pyjvl import *
from pyjvl.workspace import *
from pyjvl.workspace.tools.patinspect_tool import PatInspectTool


def test_patinspect_tool(imgs_dir):
    block = ToolBlock("test_patinspect")
    tool1 = PatInspectTool("PatInspectTool1")

    block.add_tool(tool1)

    block.add_input("image", 'Image')
    block.add_output("diff_image", 'Image')

    block.get_pin("image").add_link(tool1.get_pin("input_image"))
    tool1.get_pin("diff_image").add_link(block.get_pin("diff_image"))

    # imgs_dir
    img = open_img(imgs_dir / 'dongle' / 'dongle_02.png', mode="L")
    # set train parameters
    tool1.param.scale = 1
    tool1.param.offset = 0
    tool1.param.normalization_mode = 0

    # train single image as template
    block.image = img
    block.train1 = tool1.train_add_img(img)
    block.diff_img1 = tool1.run()
    block.run()
    assert block.diff_img1.shape == block.image.shape

    # train couple images as template, meanwhile update roi region
    tool1.param.x0 = 10
    tool1.param.y0 = 10
    tool1.param.width = 80
    tool1.param.height = 80
    tool1.param.normalization_mode = 1
    block.train2 = tool1.train_add_img(img)
    block.train2 = tool1.train_add_img(img)
    block.train2 = tool1.train_add_img(img)
    block.diff_img2 = tool1.run()
    block.run()
    assert block.diff_img2.shape == (80, 80)
