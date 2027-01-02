"""Every test starts without an access code or a second copy of the app, whatever the developer's machine has."""
import pytest

import config


@pytest.fixture(autouse=True)
def no_access_code(monkeypatch):
    monkeypatch.setattr(config, "APP_ACCESS_CODE", "")
    monkeypatch.setattr(config, "OTHER_COUNTERS_DIR", None)
    monkeypatch.setattr(config, "COUNTERS_BUCKET", "")
    monkeypatch.setattr(config, "ON_SPACE", False)
    monkeypatch.setattr(config, "APP_QUALITY_PASS", False)
    monkeypatch.setattr(config, "APP_COVERAGE_REPAIR", False)
