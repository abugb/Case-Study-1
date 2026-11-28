import pytest
from PIL import Image
from unittest.mock import Mock


@pytest.fixture(scope="session")
def app_module():
    with pytest.MonkeyPatch.context() as setup:
        setup.setenv("HF_TOKEN", "unit-test-token")
        import app
    return app


@pytest.fixture
def app(app_module, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "unit-test-token")
    return app_module


@pytest.fixture
def drawing():
    return Image.new("RGB", (8, 8), "white")


@pytest.fixture
def remote_client(app, monkeypatch):
    client = Mock()
    monkeypatch.setattr(app, "InferenceClient", Mock(return_value=client))
    return client
