'''
Copyright (C) 2023 JABIL

'''

import weakref
__all__ = ['ToolPin']


class ToolPin:
    def __init__(self, name):
        self.name = name
        self._parent = None
        self._is_input = True

    def v_type(self):
        return None if self.parent is None else type(eval(f'self.parent.{self.name}'))

    @property
    def parent(self):
        return None if self._parent is None else self._parent()

    @parent.setter
    def parent(self, v):
        self._parent = None if v is None else weakref.ref(v)

    def __str__(self):
        parent_name = '' if self.parent is None else self.parent.name
        pin_dir = 'in' if self._is_input else 'out'
        return f'ToolPin {parent_name}.{self.name} {pin_dir}'

    @property
    def is_input(self):
        return self._is_input

    @is_input.setter
    def is_input(self, v):
        self._is_input = v

    @property
    def is_output(self):
        return not self._is_input

    def is_tool_block_pin(self):
        from .tool_block import ToolBlock
        return isinstance(self.parent, ToolBlock)

    def get_container(self):
        '''
        '''
        from .tool_block import ToolBlock
        if isinstance(self.parent, ToolBlock):
            return self.parent
        return self.parent.parent

    def _get_common_container(self, other):
        container = self.get_container()
        if self.is_tool_block_pin() and container is not other.get_container():
            container = container.parent
        return container

    def can_link(self, other):
        return self._get_common_container(other).can_link(self, other)

    def add_link(self, other):
        return self._get_common_container(other).add_link(self, other)

    def get_linkable_pins(self):
        return self.get_container().get_linkable_pins(self)

    def get_linked_pins(self):
        return self.get_container().get_pin_linked_pins(self)

    def remove_link(self, other):
        return self._get_common_container(other).remove_link(self, other)

    def remove_links(self):
        return self.get_container().remove_pin_links(self)

    def fresh_linked_pins(self):
        if self.is_tool_block_pin():
            if self.is_input:
                pins = self.get_linked_pins()
                for pin in pins:
                    pin.set_value(self.value())
            elif self.is_output and self.parent.parent is not None:
                pins = self.parent.parent.get_pin_linked_pins(self)
                for pin in pins:
                    pin.set_value(self.value())
        else:
            if self.is_output:
                pins = self.get_linked_pins()
                for pin in pins:
                    pin.set_value(self.value())


    def set_value(self, v):
        if self.parent is not None:
            exec(f'self.parent.{self.name} = v')

    def value(self):
        if self.parent is None:
            return None

        return eval(f'self.parent.{self.name}')
