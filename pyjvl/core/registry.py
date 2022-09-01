'''
Copyright (C) 2022 JABIL

'''

from typing import List, Dict, Any, Callable, Optional


class _RegistryItem:

    def __init__(self, name: str, module: Callable, **kwargs):
        self.name = name
        self.module = module
        self.kwargs = {}
        self.kwargs.update(kwargs)

    def __repr__(self):
        return (f"{self.__class__.__name__}(name={self.name}, module={self.module}, "
                f"kwargs={self.kwargs})")


class Registry:
    """This class is used to register function or :class:`functools.partial` class to a registry."""

    KEYS = {}

    def __init__(self, name: str) -> None:
        self.name = name
        self.modules: Dict[str, _RegistryItem] = {}
        if name in Registry.global_keys():
            raise KeyError(f"The registry `{name}` already exists")
        Registry.KEYS[name] = self

    @classmethod
    def global_keys(cls) -> List[str]:
        return sorted(Registry.KEYS.keys())

    def __len__(self) -> int:
        return len(self.modules)

    def __contains__(self, key) -> bool:
        return key in self.modules

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, modules={self.modules})"

    def get(self,
            key,
            with_arguments=False):
        item = self.modules.get(key, None)

        if with_arguments:
            return item
        if item is None:
            return item
        else:
            return item.module

    def _register_module(
            self,
            module: Callable,
            name: Optional[str] = None,
            force: bool = False,
            **kwargs,
    ):
        if not callable(module):
            raise ValueError(f"You can only register a callable, but: {module}")

        name = name if name is not None else module.func.__name__ if hasattr(module, "func") else module.__name__

        item = _RegistryItem(name, module, **kwargs)
        if not force and name in self.modules:
            raise KeyError(f'{name} is already exists.')
        self.modules[name] = item

    def __call__(
            self,
            module: Optional[Callable[..., Any]] = None,
            name: Optional[str] = None,
            force: bool = False,
            **kwargs,
    ) -> Callable:
        """Register a Callable object to `self.modules`
        """

        if module is not None:
            self._register_module(module=module,
                                  name=name,
                                  force=force,
                                  **kwargs)
            return module

        def _register(cls):
            self._register_module(module=cls, name=name, force=force, **kwargs)
            return cls

        return _register

    def available_keys(self) -> List[str]:
        return sorted(self.modules.keys())