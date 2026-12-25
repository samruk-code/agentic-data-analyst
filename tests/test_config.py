import pytest

from app.config import Settings


def test_env_vars_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_HOST", "db.internal")
    monkeypatch.setenv("POSTGRES_PORT", "6543")
    settings = Settings(_env_file=None)
    assert settings.database_url.host == "db.internal"
    assert settings.database_url.port == 6543


def test_secrets_are_masked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key-value")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key-value")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss/word")
    settings = Settings(_env_file=None)
    assert "google-key-value" not in repr(settings)
    assert "key-value" not in repr(settings)
    assert "p@ss/word" not in repr(settings)
    assert "p@ss/word" not in str(settings.database_url)
    assert settings.database_url.password == "p@ss/word"


def test_readonly_url_uses_the_reader_role(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_USER", "owner")
    monkeypatch.setenv("POSTGRES_READER_USER", "reader")
    monkeypatch.setenv("POSTGRES_READER_PASSWORD", "reader-password")
    settings = Settings(_env_file=None)
    assert settings.readonly_database_url.username == "reader"
    assert settings.readonly_database_url.password == "reader-password"
    assert "reader-password" not in repr(settings)
