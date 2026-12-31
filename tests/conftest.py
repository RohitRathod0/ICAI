"""Every test starts without an access code, whatever the developer's .env says."""
import pytest

import config


@pytest.fixture(autouse=True)
def no_access_code(monkeypatch):
    monkeypatch.setattr(config, "APP_ACCESS_CODE", "")
