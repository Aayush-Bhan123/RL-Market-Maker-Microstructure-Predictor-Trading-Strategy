import pytest


@pytest.fixture(autouse=True)
def no_real_credentials(tmp_path, monkeypatch):
    """The bot scripts read .env when they start. In a test they must not find the real one."""
    monkeypatch.setattr("src.live.alpaca_client.ENV_FILE", tmp_path / "no.env")
