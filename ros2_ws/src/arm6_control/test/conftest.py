import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # import arm6_control without installing

from arm6_control.core.kinematics import Arm6  # noqa: E402


@pytest.fixture(scope="session")
def arm():
    return Arm6()
