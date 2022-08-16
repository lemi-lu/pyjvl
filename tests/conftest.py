import pytest
from pathlib import Path


@pytest.fixture(scope="session")
def data_dir():
    return Path('./data').absolute()


@pytest.fixture(scope="session")
def imgs_dir():
    return Path('./data/images').absolute()


@pytest.fixture(scope="session")
def dltp_dir():
    return Path('./data/projects').absolute()
