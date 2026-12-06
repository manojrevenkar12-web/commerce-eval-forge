import copy

import pytest

from forge.config import lab, platform, world
from forge.world.market import build


@pytest.fixture(scope="session")
def W():
    return world()


@pytest.fixture(scope="session")
def P():
    return platform()


@pytest.fixture(scope="session")
def L():
    return lab()


@pytest.fixture(scope="session")
def small(W):
    w = copy.deepcopy(W)
    w["users"] = 300
    w["agent_tasks"] = 60
    return build(w, "dev", 7)
