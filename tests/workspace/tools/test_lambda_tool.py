'''
Copyright (C) 2022 JABIL

'''
from pyjvl import *
from pyjvl.workspace import *


def test_lambda_tool():
    block = ToolBlock("B1")
    tool1 = LambdaTool("T1")
    tool2 = LambdaTool("T2")

    block.add_tool(tool1)
    block.add_tool(tool2)

    tool1.add_input("a", 'float')
    tool1.add_input("b", 'float')
    tool1.add_output("c", 'float')
    tool1.add_output("d", 'float')
    tool1.set_script("c=a+b;d=a-b")

    tool2.add_input("x", 'float')
    tool2.add_input("y", 'float')
    tool2.add_output("z", 'float')
    tool2.set_script("z=x*y")

    block.add_input("in1", 'float')
    block.add_input("in2", 'float')
    block.add_output("out", 'float')

    block.get_pin("in1").add_link(tool1.get_pin("a"))
    block.get_pin("in2").add_link(tool1.get_pin("b"))

    tool1.get_pin("c").add_link(tool2.get_pin("x"))
    tool1.get_pin("d").add_link(tool2.get_pin("y"))

    tool2.get_pin("z").add_link(block.get_pin("out"))
    for i in range(100):
        in1 = np.random.rand()
        in2 = np.random.rand()
        block.in1 = in1
        block.in2 = in2
        block.run()
        out = (in1+in2)*(in1-in2)
        assert out == block.out
