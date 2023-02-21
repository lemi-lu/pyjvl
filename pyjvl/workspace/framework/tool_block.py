'''
Copyright (C) 2023 JABIL

'''
import os
from pathlib import Path
from .tool_base import ToolBase
from .tool_pin import ToolPin
from .data_binding import DataBinding


__all__ = ['ToolBlock']


class ToolBlock(ToolBase):
    DEFAULT_SCRIPT_PATH = Path(os.path.realpath(__file__)).parent / 'default_script.py'

    def __init__(self, name):
        super().__init__(name)
        self.tools = []
        self.links = []
        self.script = self.DEFAULT_SCRIPT_PATH.read_text()

    def update_weakref_after_deepcopy(self):
        super().update_weakref_after_deepcopy()
        for tool in self.tools:
            tool.parent = self
            tool.update_weakref_after_deepcopy()

    def add_tool(self, tool):
        tool.parent = self
        self.tools.append(tool)

    def remove_tool(self, tool):
        if tool in self.tools:
            self.remove_tool_links(tool)
            self.tools.remove(tool)
            tool.parent = None

    def add_link(self, pina, pinb):
        if not self.can_link(pina, pinb):
            print(f'{pina} can not link to {pinb}!!!')
            return False
        in_pin, out_pin = pina, pinb
        if pina.is_output:
            in_pin, out_pin = pinb, pina
        self.links.append(DataBinding(out_pin, in_pin))
        return True

    def _can_link_scope_check(self, pina, pinb):
        # pinA and pinB are not part of the same ToolBlock scope
        if pina.get_container() is not self and pina.get_container().parent is not self:
            return False
        if pinb.get_container() is not self and pinb.get_container().parent is not self:
            return False
        return True

    def can_link(self, pina, pinb):
        from .all_type import type_is_compatible
        if not self._can_link_scope_check(pina, pinb):
            return False

        # pinA and pinB are both source pins
        # pinA and pinB are both destination pins
        if pina.is_input:
            if pina in self.inputs:
                # pina is current toolblock's input pin
                if pinb.is_output:
                    return False
            else:
                if pinb.is_input and pinb not in self.inputs:
                    return False
        else:
            if pina in self.outputs:
                # pina is current toolblock's output pin
                if pinb.is_input:
                    return False
            else:
                if pinb.is_output and pinb not in self.outputs:
                    return False

        # pinA or pinB are have incompatible PinTypes
        in_pin, out_pin = pina, pinb
        if pina.is_output:
            in_pin, out_pin = pinb, pina
        return type_is_compatible(out_pin.v_type(), in_pin.v_type())

    def remove_link(self, pina, pinb):
        find_link = None
        for link in self.links:
            if link.src is pina and link.dst is pinb:
                find_link = link
                break
            if link.src is pinb and link.dst is pina:
                find_link = link
                break
        if find_link is not None:
            self.links.remove(find_link)
            return True
        return False

    def remove_pin_links(self, pin):
        find_links = []
        for link in self.links:
            if link.src is pin or link.dst is pin:
                find_links.append(link)
        for link in find_links:
            self.links.remove(link)
        return len(find_links)

    def remove_tool_links(self, tool):
        num = 0
        for pin in tool.inputs:
            num += self.remove_pin_links(pin)
        for pin in tool.outputs:
            num += self.remove_pin_links(pin)
        return num

    def remove_all_links(self):
        self.links.clear()

    def get_linkable_pins(self, pin):
        pins = []
        for tool in self.tools:
            if tool != pin.parent:
                for other in tool.inputs:
                    if self.can_link(pin, other):
                        pins.append(other)
                for other in tool.outputs:
                    if self.can_link(pin, other):
                        pins.append(other)
        return pins

    def get_pin_linked_pins(self, pin):
        find_pins = []
        for link in self.links:
            if link.src is pin:
                find_pins.append(link.dst)
            elif link.dst is pin:
                find_pins.append(link.src)
        return find_pins

    def run(self):
        exec(self.script)
        exec('run(self)')
