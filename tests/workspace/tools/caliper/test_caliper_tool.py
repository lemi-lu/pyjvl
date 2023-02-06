'''
Copyright (C) 2022 JABIL

'''
from pyjvl import *
from pyjvl.workspace import *


def test_caliper_tool(imgs_dir):
    block = ToolBlock("B1")
    tool1 = CaliperTool("CaliperTool1")

    block.add_tool(tool1)

    block.add_input("image", 'Image')
    block.add_output("count", 'int')
    block.add_output("x", 'float')
    block.add_output("y", 'float')

    block.get_pin("image").add_link(tool1.get_pin("input_image"))
    tool1.get_pin("result.count").add_link(block.get_pin("count"))
    tool1.get_pin("result.edges[0].x").add_link(block.get_pin("x"))
    tool1.get_pin("result.edges[0].y").add_link(block.get_pin("y"))

    tool1.edge_param.transition = tool1.edge_param.TransitionNegative
    tool1.edge_param.sigma = 1.0
    tool1.edge_param.threshold = 5.0

    tool1.region.x = 72.0
    tool1.region.y = 408.0
    tool1.region.w = 108.0
    tool1.region.h = 28.0
    tool1.region.r = 0.0

    img = open_img(imgs_dir / 'dongle' / 'dongle_01.png')

    block.image = img
    block.run()
    assert block.count == 1
    assert np.isclose([block.x, block.y], [51.7, 408.5], atol=1.0).all()
