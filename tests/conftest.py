import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from p02 import paths  # noqa: E402
from p02.data import load_source  # noqa: E402
from p02.features import build_features  # noqa: E402
from p02.splits import build_splits  # noqa: E402


@pytest.fixture(scope="session")
def source():
    if not paths.SOURCE.exists():
        pytest.skip("the enrollment table is not distributed (see DATA.md)")
    return load_source()


@pytest.fixture(scope="session")
def features(source):
    return build_features(source)


@pytest.fixture(scope="session")
def splits(source):
    return build_splits(source)
