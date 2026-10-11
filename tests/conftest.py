import pytest

from recoverlab.simulator import Simulator


@pytest.fixture
def sim():
    with Simulator() as worker:
        worker.reset({})
        yield worker
