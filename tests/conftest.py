"""Shared fixtures: a freshly generated dataset in a temporary directory."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from triage import data_gen  # noqa: E402
from triage.store import KnowledgeBase  # noqa: E402


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("data")
    data_gen.write(path)
    return path


@pytest.fixture(scope="session")
def kb(data_dir) -> KnowledgeBase:
    return KnowledgeBase(data_dir)
