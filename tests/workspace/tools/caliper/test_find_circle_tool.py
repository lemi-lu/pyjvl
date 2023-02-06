'''
Copyright (C) 2022 JABIL

'''
from pyjvl import *
from pyjvl.workspace import *


def test_find_circle_tool(imgs_dir):
    block = ToolBlock("B1")
    tool1 = FindCircleTool("FindCircleTool")

    block.add_tool(tool1)

    block.add_input("image", 'Image')
    block.add_output("circle", 'Circle')

    block.get_pin("image").add_link(tool1.get_pin("input_image"))
    tool1.get_pin("result.circle").add_link(block.get_pin("circle"))

    tool1.edge_param.transition = tool1.edge_param.TransitionNegative
    tool1.edge_param.select = tool1.edge_param.SelectFirst
    tool1.edge_param.sigma = 1.0
    tool1.edge_param.threshold = 5.0

    tool1.shape_param.length1 = 30.0
    tool1.shape_param.length2 = 5.0
    tool1.shape_param.num_measures = 8
    tool1.shape_param.arc.x = 570.0
    tool1.shape_param.arc.y = 420.0
    tool1.shape_param.arc.radius = 60.0
    tool1.shape_param.arc.start_phi = 0
    tool1.shape_param.arc.end_phi = 3.14

    tool1.fit_param.min_score = 0.1

    img = open_img(imgs_dir / 'dongle' / 'dongle_02.png')

    block.image = img
    block.run()
    circle = block.circle
    assert np.isclose([circle.x, circle.y, circle.radius],
            [572.0, 418.0, 59.9], atol=1.0).all()
