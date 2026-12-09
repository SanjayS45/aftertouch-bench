import pytest

from aftertouch.env import AfterTouchEnv


@pytest.fixture(scope="session")
def blind_env():
    return AfterTouchEnv(render=False)


@pytest.fixture(scope="session")
def env():
    return AfterTouchEnv()
