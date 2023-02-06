'''
Copyright (C) 2023 JABIL

'''
from pyjvl.workspace.framework import ToolBase, ToolPin


__all__ = ['LambdaTool']


class LambdaTool(ToolBase):
    ''' LambdaTool

        t = LambdaTool('xxx')
        t.add_input('a', float)
        t.add_input('b', float)
        t.add_output('c', float)
        t.set_script('c = a + b')
    '''
    def __init__(self, name):
        super().__init__(name)
        self.script = ''

    def set_script(self, v):
        self.script = v

    def run(self):
        '''
            eval('c = a + b')
        '''
        for pin in self.inputs:
            exec(f'{pin.name} = pin.value()')
        for pin in self.outputs:
            exec(f'{pin.name} = pin.value()')
        exec(self.script)
        for pin in self.outputs:
            exec(f'pin.set_value({pin.name})')
