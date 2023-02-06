'''
Copyright (C) 2023 JABIL

'''
import copy
import weakref
from .shareable_base import ShareableBase
from .tool_pin import ToolPin


__all__ = ['ToolBase']


class ToolBase(ShareableBase):
    def __init__(self, name):
        self.name = name
        self._parent = None
        self.inputs = []
        self.outputs = []
        self.enabled = True
        self.run_status = None

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if hasattr(self, f'__{name}_pin'):
            getattr(self, f'__{name}_pin').fresh_linked_pins()

    def get_pin(self, name):
        if hasattr(self, f'__{name}_pin'):
            return getattr(self, f'__{name}_pin')
        return None

    @property
    def parent(self):
        return None if self._parent is None else self._parent()

    @parent.setter
    def parent(self, v):
        self._parent = None if v is None else weakref.ref(v)

    def update_weakref_after_deepcopy(self):
        for pin in self.inputs:
            pin.parent = self
        for pin in self.outputs:
            pin.parent = self

    def copy(self):
        new = copy.deepcopy(self)
        new.update_weakref_after_deepcopy()
        return new

    def add_input(self, name, _type_str=None):
        from .all_type import create_type
        if _type_str is not None:
            _v = create_type(_type_str)
            setattr(self, name, _v)
        pin = ToolPin(name)
        pin.parent = self
        pin.is_input = True
        self.inputs.append(pin)
        setattr(self, f'__{name}_pin', pin)

    def add_inputs(self, *args):
        for name in args:
            self.add_input(name)

    def remove_input(self, pin):
        if pin in self.inputs:
            pin.remove_links()
            self.inputs.remove(pin)
            delattr(self, f'__{pin.name}_pin')

    def add_output(self, name, _type_str=None):
        from .all_type import create_type
        if _type_str is not None:
            _v = create_type(_type_str)
            setattr(self, name, _v)
        pin = ToolPin(name)
        pin.parent = self
        pin.is_input = False
        self.outputs.append(pin)
        setattr(self, f'__{name}_pin', pin)

    def add_outputs(self, *args):
        for name in args:
            self.add_output(name)

    def remove_output(self, pin):
        if pin in self.outputs:
            pin.remove_links()
            self.outputs.remove(pin)
            delattr(self, f'__{pin.name}_pin')

    def fresh_outputs_linked_pins(self):
        for out in self.outputs:
            out.fresh_linked_pins()

    def run(self):
        pass
