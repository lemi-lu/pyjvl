import os
import glob
import sys
import shutil
import setuptools
from functools import partial
from itertools import chain
from setuptools.extension import Extension
from importlib.util import module_from_spec, spec_from_file_location
from Cython.Build import cythonize
from Cython.Distutils import build_ext

_PATH_ROOT = os.path.dirname(__file__)


def _load_py_module(fname, pkg="pyjvl"):
    spec = spec_from_file_location(
        os.path.join(pkg, fname),
        os.path.join(_PATH_ROOT, pkg, fname),
    )
    py = module_from_spec(spec)
    spec.loader.exec_module(py)
    return py


about = _load_py_module("__about__.py")

setuptools.setup(
    name="pyjvl",
    description=about.__docs__,
    author=about.__author__,
    author_email=about.__author_email__,
    url=about.__homepage__,
    version=about.__version__,
    license=about.__license__,
    packages=setuptools.find_packages(exclude=["tests", "tests.*"]),
    include_package_data=True,
    entry_points={
        "console_scripts": ["pyjvl=pyjvl.__main__:main"],
    },
    classifiers=[
        "Environment :: Console",
        "Natural Language :: Chinese",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    zip_safe=False,
    python_requires=">=3.7",
)
