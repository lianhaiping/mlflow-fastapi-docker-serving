"""Shared test setup: an API client running on the tiny dummy model (no data, no MLflow needed)."""
import pytest
from fastapi.testclient import TestClient

from serving.tests.make_dummy_model import FEATURES, make


@pytest.fixture(scope="session")
def dummy_client(tmp_path_factory, monkeypatch_session):
    model_dir = make(str(tmp_path_factory.mktemp("dummy_model")))
    monkeypatch_session.setenv("MODEL_DIR", model_dir)
    from serving.app.main import app
    with TestClient(app) as client:          # "with" runs the start-up step that loads the model
        yield client


@pytest.fixture(scope="session")
def monkeypatch_session():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.fixture
def transaction():
    """One valid transaction: every feature 0.0."""
    return {f: 0.0 for f in FEATURES}
