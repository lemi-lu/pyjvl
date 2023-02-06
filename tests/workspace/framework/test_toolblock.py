'''
Copyright (C) 2022 JABIL

'''
from pyjvl import *
from pyjvl.workspace import *


def test_toolblock_basic():
    def func_b2(c, d):
        f = c + c
        g = max(f, d)
        return g

    def func_b1(a, b):
        c = a+b
        d = max(a, b)
        e = func_b2(c, d)
        return e
    '''
    ToolBlock("B1")          ToolBlock("B2")
    |<-- inputs              |<-- inputs
        |--> a                   |--> c
        |--> b                   |--> d
    |- Add                   |- Add
        |<-- a                   |<-- c
        |<-- b                   |<-- c
        |--> c                   |--> f
    |- Max                   |- Max
        |<-- a                   |<-- f
        |<-- b                   |<-- d
        |--> d                   |--> g
    |- ToolBlock("B2")       |--> outputs
        |<-- c                   |<-- g
        |<-- d
        |--> e
    |--> outputs
        |<-- e
    '''
    class AddTool(ToolBase):
        def __init__(self, name):
            super().__init__(name)
            self.in1 = 0.0
            self.in2 = 0.0
            self.out = 0.0
            self.add_inputs('in1', 'in2')
            self.add_outputs('out')

        def run(self):
            self.out = self.in1 + self.in2
            print(f'{self.out} = {self.in1} + {self.in2}')


    class MaxTool(ToolBase):
        def __init__(self, name):
            super().__init__(name)
            self.in1 = 0.0
            self.in2 = 0.0
            self.out = 0.0
            self.add_inputs('in1', 'in2')
            self.add_outputs('out')

        def run(self):
            self.out = max(self.in1, self.in2)
            print(f'{self.out} = max({self.in1}, {self.in2})')


    b1 = ToolBlock("B1")

    t1 = AddTool("T1")
    t2 = MaxTool("T2")

    b2 = ToolBlock("B2")

    t21 = AddTool("T21")
    t22 = MaxTool("T22")

    b1.add_tool(t1)
    b1.add_tool(t2)
    b1.add_tool(b2)

    b2.add_tool(t21)
    b2.add_tool(t22)

    b1.add_input("in1", 'float')
    b1.add_input("in2", 'float')
    b1.add_output("out", 'float')

    b2.add_input("in1", 'float')
    b2.add_input("in2", 'float')
    b2.add_output("out", 'float')

    b1.get_pin('in1').add_link(t1.get_pin('in1'))
    b1.get_pin('in2').add_link(t1.get_pin('in2'))

    b1.get_pin('in1').add_link(t2.get_pin('in1'))
    b1.get_pin('in2').add_link(t2.get_pin('in2'))

    t1.get_pin('out').add_link(b2.get_pin('in1'))
    t2.get_pin('out').add_link(b2.get_pin('in2'))
    b2.get_pin('out').add_link(b1.get_pin('out'))

    b2.get_pin('in1').add_link(t21.get_pin('in1'))
    b2.get_pin('in1').add_link(t21.get_pin('in2'))
    t21.get_pin('out').add_link(t22.get_pin('in1'))
    b2.get_pin('in2').add_link(t22.get_pin('in2'))
    t22.get_pin('out').add_link(b2.get_pin('out'))

    for i in range(100):
        a = np.random.rand()
        b = np.random.rand()
        b1.in1 = a
        b1.in2 = b
        b1.run()
        e = b1.out
        assert e == func_b1(a, b)


def test_toolblock_basic1():
    def func_b2(c, d):
        f = c + c
        g = max(f, d)
        return g

    def func_b1(a, b):
        c = a+b
        d = max(a, b)
        e = func_b2(c, d)
        h = func_b2(e, d)
        return h
    '''
    ToolBlock("B1")          ToolBlock("B2")
    |<-- inputs              |<-- inputs
        |--> a                   |--> c
        |--> b                   |--> d
    |- Add                   |- Add
        |<-- a                   |<-- c
        |<-- b                   |<-- c
        |--> c                   |--> f
    |- Max                   |- Max
        |<-- a                   |<-- f
        |<-- b                   |<-- d
        |--> d                   |--> g
    |- ToolBlock("B2")       |--> outputs
        |<-- c                   |<-- g
        |<-- d
        |--> e
    |- ToolBlock("B3")
        |<-- e
        |<-- d
        |--> o
    |--> outputs
        |<-- e
    '''

    class AddTool(ToolBase):
        def __init__(self, name):
            super().__init__(name)
            self.in1 = 0.0
            self.in2 = 0.0
            self.out = 0.0
            self.add_inputs('in1', 'in2')
            self.add_outputs('out')

        def run(self):
            self.out = self.in1 + self.in2
            print(f'{self.out} = {self.in1} + {self.in2}')


    class MaxTool(ToolBase):
        def __init__(self, name):
            super().__init__(name)
            self.in1 = 0.0
            self.in2 = 0.0
            self.out = 0.0
            self.add_inputs('in1', 'in2')
            self.add_outputs('out')

        def run(self):
            self.out = max(self.in1, self.in2)
            print(f'{self.out} = max({self.in1}, {self.in2})')

    b1 = ToolBlock("B1")

    t1 = AddTool("T1")
    t2 = MaxTool("T2")

    b2 = ToolBlock("B2")

    t21 = AddTool("T21")
    t22 = MaxTool("T22")

    b1.add_tool(t1)
    b1.add_tool(t2)
    b1.add_tool(b2)

    b2.add_tool(t21)
    b2.add_tool(t22)

    b1.add_input("in1", 'float')
    b1.add_input("in2", 'float')
    b1.add_output("out", 'float')

    b2.add_input("in1", 'float')
    b2.add_input("in2", 'float')
    b2.add_output("out", 'float')

    b1.get_pin('in1').add_link(t1.get_pin('in1'))
    b1.get_pin('in2').add_link(t1.get_pin('in2'))

    b1.get_pin('in1').add_link(t2.get_pin('in1'))
    b1.get_pin('in2').add_link(t2.get_pin('in2'))

    t1.get_pin('out').add_link(b2.get_pin('in1'))
    t2.get_pin('out').add_link(b2.get_pin('in2'))

    b2.get_pin('in1').add_link(t21.get_pin('in1'))
    b2.get_pin('in1').add_link(t21.get_pin('in2'))
    t21.get_pin('out').add_link(t22.get_pin('in1'))
    b2.get_pin('in2').add_link(t22.get_pin('in2'))
    t22.get_pin('out').add_link(b2.get_pin('out'))

    b3 = b2.copy()
    b3.name = "B3"
    b1.add_tool(b3)
    b2.get_pin('out').add_link(b3.get_pin('in1'))
    t2.get_pin('out').add_link(b3.get_pin('in2'))
    b3.get_pin('out').add_link(b1.get_pin('out'))

    new_b1 = ToolBlock.loads(b1.dumps())
    for i in range(100):
        a = np.random.rand()
        b = np.random.rand()
        new_b1.in1 = a
        new_b1.in2 = b
        new_b1.run()
        e = new_b1.out
        assert e == func_b1(a, b)
