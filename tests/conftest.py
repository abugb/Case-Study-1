from unittest.mock import Mock
import pytest
from PIL import Image


@pytest.fixture(scope="session")
def app_module():
    with pytest.MonkeyPatch.context() as setup:
        setup.setenv("GOOGLE_CLOUD_PROJECT", "unit-test-project")
        setup.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
        import app
    return app


@pytest.fixture
def app(app_module, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "unit-test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.delenv("GOOGLE_SERVICE_ACCOUNT_JSON", raising=False)
    return app_module


@pytest.fixture
def drawing():
    return Image.new("RGB", (8, 8), "white")


@pytest.fixture
def vertex_client(app, monkeypatch):
    client = Mock()
    factory = Mock(return_value=client)
    monkeypatch.setattr(app.genai, "Client", factory)
    return client, factory
