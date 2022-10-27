import os
from pathlib import Path
os.environ['JVLROOT'] = Path(os.path.realpath(__file__)).parent.parent.as_posix()
from .libjvl import *
