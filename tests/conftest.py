from dataclasses import dataclass
from pathlib import Path

import pytest

from sentinel.cli import demo
from sentinel.service import Scorer
from sentinel.settings import Settings
from sentinel.store import Store
from sentinel.workflow import Workflow


@dataclass
class Lifecycle:
    workflow: Workflow
    result: dict


@pytest.fixture(scope="session")
def lifecycle(tmp_path_factory: pytest.TempPathFactory) -> Lifecycle:
    settings = Settings(state_dir=tmp_path_factory.mktemp("lifecycle"), api_key=None)
    store = Store(settings.database)
    workflow = Workflow(settings, store, Scorer(settings, store))
    return Lifecycle(workflow, demo(workflow))


@pytest.fixture
def isolated_workflow(lifecycle: Lifecycle, tmp_path: Path) -> Workflow:
    from shutil import copytree

    settings = Settings(state_dir=tmp_path, api_key=None)
    origin = lifecycle.workflow
    store = Store(settings.database)
    with origin.store.connect() as source, store.connect() as target:
        source.backup(target)
    copytree(origin.settings.artifacts, settings.artifacts)
    return Workflow(settings, store, Scorer(settings, store))
