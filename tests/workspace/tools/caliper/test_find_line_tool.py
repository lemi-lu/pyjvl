'''
Copyright (C) 2022 JABIL

'''
from pyjvl import *
from pyjvl.workspace import *


def test_find_line_tool(imgs_dir):
    block = ToolBlock("B1")
    tool1 = FindLineTool("FindLineTool")

    block.add_tool(tool1)

    block.add_input("image", 'Image')
    block.add_output("line", 'Line')

    block.get_pin("image").add_link(tool1.get_pin("input_image"))
    tool1.get_pin("result.line").add_link(block.get_pin("line"))

    tool1.edge_param.transition = tool1.edge_param.TransitionPositive
    tool1.edge_param.sigma = 1.0
    tool1.edge_param.threshold = 5.0

    tool1.shape_param.length1 = 80.0
    tool1.shape_param.length2 = 10.0
    tool1.shape_param.num_measures = 6
    tool1.shape_param.line.x_begin = 88.0
    tool1.shape_param.line.y_begin = 366.0
    tool1.shape_param.line.x_end = 288.0
    tool1.shape_param.line.y_end = 366.0

    tool1.fit_param.min_score = 0.1

    img = open_img(imgs_dir / 'dongle' / 'dongle_01.png')

    block.image = img
    block.run()
    line = block.line
    assert np.isclose([line.x_begin, line.y_begin, line.x_end, line.y_end],
            [87.6, 367.1, 287.2, 380.1], atol=1.0).all()
