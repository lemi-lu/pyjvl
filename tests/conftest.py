import os
import pytest
from pathlib import Path


@pytest.fixture(scope="session")
def data_dir():
    return Path(os.path.realpath(__file__)).parent / 'data'


@pytest.fixture(scope="session")
def imgs_dir(data_dir):
    return data_dir / 'images'


@pytest.fixture(scope="session")
def dltp_dir(data_dir):
    return data_dir / 'projects'
