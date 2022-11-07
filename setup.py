import os
import os.path as osp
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


def get_extensions():
    # get py list
    py_list = glob.glob(osp.join('./pyjvl/', '**', '*.py'), recursive=True)
    code_py_list = [py for py in py_list if not osp.basename(py).startswith('__')]
    return code_py_list


def get_packages():
    pkgs = ['pyjvl']
    print('pkgs:', pkgs)
    return pkgs


def get_package_data():
    all_file = glob.glob('./pyjvl/**/*', recursive=True)
    all_data = []
    for p in all_file:
        if '__pycache__' not in p and '.' in osp.basename(p):
            if osp.basename(p).startswith('__') or not p.endswith('.py'):
                all_data.append(p[8:])
    pkg_data = {'pyjvl': all_data}
    print('pkg_data:', pkg_data)
    return pkg_data


def _load_py_module(fname, pkg="pyjvl"):
    spec = spec_from_file_location(
        os.path.join(pkg, fname),
        os.path.join(_PATH_ROOT, pkg, fname),
    )
    py = module_from_spec(spec)
    spec.loader.exec_module(py)
    return py


about = _load_py_module("__about__.py")

packages = setuptools.find_packages(exclude=["tests", "tests.*"])
package_data = get_package_data()

kwargs = {}
for arg in sys.argv[:]:
    if 'BUILD_SO' in arg:
        sys.argv.remove(arg)
        packages = get_packages()
        kwargs['cmdclass'] = {'build_ext': build_ext}
        code_py_list = get_extensions()
        print('code_py_list:', code_py_list)
        cython_ext_modules = cythonize(code_py_list,
                              build_dir="build",
                              compiler_directives={'language_level': 3})
        kwargs['ext_modules'] = cython_ext_modules


setuptools.setup(
    name="pyjvl",
    description=about.__docs__,
    author=about.__author__,
    author_email=about.__author_email__,
    url=about.__homepage__,
    version=about.__version__,
    license=about.__license__,
    packages=packages,
    package_data=package_data,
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
    **kwargs
)
