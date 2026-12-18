"""Tests for settings loading, secrets handling and the password check."""

import pytest

from expense_agent.settings import (
    DEFAULT_MAX_QUESTIONS_PER_DAY,
    DEFAULT_MAX_QUESTIONS_PER_SESSION,
    SettingsError,
    apply_secrets,
    load_app_settings,
    password_matches,
)

REQUIRED = {"GOOGLE_API_KEY": "test-key", "GEMINI_MODEL": "gemini-test"}


def test_defaults_apply_when_only_required_settings_are_given():
    settings = load_app_settings(REQUIRED)
    assert settings.app_password is None
    assert settings.max_questions_per_session == DEFAULT_MAX_QUESTIONS_PER_SESSION
    assert settings.max_questions_per_day == DEFAULT_MAX_QUESTIONS_PER_DAY


def test_limits_and_password_are_read():
    settings = load_app_settings(
        {**REQUIRED, "APP_PASSWORD": "s3cret", "MAX_QUESTIONS_PER_SESSION": " 5 ", "MAX_QUESTIONS_PER_DAY": "20"}
    )
    assert settings.app_password == "s3cret"
    assert (settings.max_questions_per_session, settings.max_questions_per_day) == (5, 20)


def test_blank_password_means_no_password():
    assert load_app_settings({**REQUIRED, "APP_PASSWORD": "   "}).app_password is None


def test_password_is_not_in_repr():
    settings = load_app_settings({**REQUIRED, "APP_PASSWORD": "s3cret"})
    assert "s3cret" not in repr(settings)


@pytest.mark.parametrize("missing", ["GOOGLE_API_KEY", "GEMINI_MODEL"])
def test_missing_required_setting_is_named_without_values(missing):
    environ = {**REQUIRED, missing: " "}
    with pytest.raises(SettingsError) as caught:
        load_app_settings(environ)
    assert missing in str(caught.value)
    assert "test-key" not in str(caught.value)


@pytest.mark.parametrize("value", ["ten", "0", "-3", "2.5"])
def test_invalid_limit_is_rejected(value):
    with pytest.raises(SettingsError, match="MAX_QUESTIONS_PER_DAY"):
        load_app_settings({**REQUIRED, "MAX_QUESTIONS_PER_DAY": value})


def test_secrets_fill_in_missing_settings_only():
    environ = {"GEMINI_MODEL": "from-env"}
    secrets = {
        "GEMINI_MODEL": "from-secrets",
        "GOOGLE_API_KEY": "secret-key",
        "MAX_QUESTIONS_PER_DAY": 25,
        "UNRELATED": "ignored",
        "APP_PASSWORD": True,
        "GEMINI_FALLBACK_MODELS": {"nested": "table"},
    }
    apply_secrets(secrets, environ)
    assert environ == {
        "GEMINI_MODEL": "from-env",
        "GOOGLE_API_KEY": "secret-key",
        "MAX_QUESTIONS_PER_DAY": "25",
    }


def test_password_matches_only_the_exact_password():
    assert password_matches("s3cret", "s3cret")
    assert not password_matches("s3cre", "s3cret")
    assert not password_matches("S3CRET", "s3cret")
    assert not password_matches("", "s3cret")
    assert password_matches("pässwörd", "pässwörd")
