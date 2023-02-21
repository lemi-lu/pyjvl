"""
Copyright (C) 2022 JABIL

"""
from pyjvl import *
from pyjvl.workspace import *
from pyjvl.workspace.tools.beadinspect_tool import BeadInspectTool


def test_beadinspect_tool(imgs_dir):
    block = ToolBlock("test_beadinspect")
    tool1 = BeadInspectTool("BeadInspectTool")

    block.add_tool(tool1)

    block.add_input("image", 'Image')
    block.add_output("count", 'int')
    block.add_output("defects", 'list')
    block.add_output("defects_index", 'list')

    block.get_pin("image").add_link(tool1.get_pin("input_image"))
    tool1.get_pin("result.count").add_link(block.get_pin("count"))
    tool1.get_pin("result.defects").add_link(block.get_pin("defects"))
    tool1.get_pin("result.defects_index").add_link(block.get_pin("defects_index"))

    # imgs_dir
    # img = open_img(imgs_dir / 'dongle' / 'dongle_02.png', mode="L")
    img_path1 = r"D:\workdata\code\mytest\vpro_operator\beadinspect\mybead\pixel5.bmp"
    img1 = cv2.imread(img_path1, 0)
    img_path2 = r"D:\workdata\code\mytest\vpro_operator\beadinspect\mybead\pixel5_defect.bmp"
    img2 = cv2.imread(img_path2, 0)

    # set train parameters
    # First, you need to open the image and set several points in the preset area of the image
    coords = np.array([[291, 58], [285, 73], [280, 90], [280, 95], [282, 128], [285, 148], [298, 204], [300, 213],
                       [298, 222], [289, 235], [290, 234], [277, 255], [271, 271]])
    # test single side OK image
    tool1.param.train_img = img1
    tool1.param.coords = coords
    tool1.param.max_dist_coord_with_coord = 20
    tool1.param.caliper_shape_length1 = 20
    tool1.param.caliper_shape_length1 = 5
    tool1.param.caliper_edge_transition = 'positive'
    tool1.param.caliper_edge_mode = 'single'
    tool1.param.single_coverage_max = 2
    block.image = img2
    tool1.train()
    block.run()
    assert block.count == 0
    assert len(block.defects) == 0
    assert block.defects_index == []

    # test single side NG image
    tool1.param.caliper_edge_transition = 'negative'
    block.image = img2
    tool1.train()
    block.run()
    assert block.count == 1
    assert len(block.defects) == 1
    assert block.defects_index == [3]

    # test multi side OK image
    tool1.param.train_img = img1
    tool1.param.coords = coords
    tool1.param.max_dist_coord_with_coord = 20
    tool1.param.caliper_shape_length1 = 20
    tool1.param.caliper_shape_length1 = 5
    tool1.param.caliper_edge_mode = 'couple'
    tool1.param.couple_width_max = 2
    block.image = img1
    tool1.train()
    block.run()
    assert block.count == 0
    assert len(block.defects) == 0
    assert block.defects_index == []

    # test multi side NG image
    tool1.param.caliper_edge_mode = 'couple'
    block.image = img2
    tool1.train()
    block.run()
    assert block.count == 1
    assert len(block.defects) == 1
    assert block.defects_index == [3]
