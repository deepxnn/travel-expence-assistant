"""Settings for the web app, read from the environment.

Locally they come from `.env` (python-dotenv). On Streamlit Community Cloud they come
from the app's secrets, which `apply_secrets` copies into the environment, so the
agent code reads every setting the same way: from `os.environ`.
"""

import hmac
import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv

SETTING_NAMES = (
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "GEMINI_FALLBACK_MODELS",
    "GEMINI_REASONING_EFFORT",
    "APP_PASSWORD",
    "MAX_QUESTIONS_PER_SESSION",
    "MAX_QUESTIONS_PER_DAY",
)
REQUIRED_SETTINGS = ("GOOGLE_API_KEY", "GEMINI_MODEL")
DEFAULT_MAX_QUESTIONS_PER_SESSION = 10
DEFAULT_MAX_QUESTIONS_PER_DAY = 40


class SettingsError(ValueError):
    """A setting is missing or invalid. The message names settings, never their values."""


@dataclass(frozen=True)
class AppSettings:
    # repr=False keeps the password out of logs and tracebacks.
    app_password: str | None = field(repr=False)
    max_questions_per_session: int
    max_questions_per_day: int


def apply_secrets(secrets: Mapping[str, Any], environ: MutableMapping[str, str] = os.environ) -> None:
    """Copy the known settings from `secrets` into `environ`.

    A value the environment already has is kept, so a local `.env` or shell variable
    wins over a secrets file. Nested tables and booleans are ignored.
    """
    for name in SETTING_NAMES:
        value = secrets.get(name)
        if name in environ or isinstance(value, bool) or not isinstance(value, (str, int, float)):
            continue
        environ[name] = str(value)


def load_app_settings(environ: Mapping[str, str] | None = None) -> AppSettings:
    """Read and check the app's settings; with no `environ`, load `.env` into os.environ first.

    Raises:
        SettingsError: If a required setting is missing or a limit is not a whole
            number of at least 1.
    """
    if environ is None:
        load_dotenv()
        environ = os.environ

    missing = [name for name in REQUIRED_SETTINGS if not environ.get(name, "").strip()]
    if missing:
        raise SettingsError(
            f"Missing setting(s): {', '.join(missing)}. Set them in .env (local) or in the "
            "app's secrets (Streamlit Community Cloud)."
        )

    password = environ.get("APP_PASSWORD", "")
    return AppSettings(
        app_password=password if password.strip() else None,
        max_questions_per_session=_positive_int(
            environ, "MAX_QUESTIONS_PER_SESSION", DEFAULT_MAX_QUESTIONS_PER_SESSION
        ),
        max_questions_per_day=_positive_int(
            environ, "MAX_QUESTIONS_PER_DAY", DEFAULT_MAX_QUESTIONS_PER_DAY
        ),
    )


def password_matches(given: str, expected: str) -> bool:
    """Compare in constant time, so response time does not reveal how much matched."""
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


def _positive_int(environ: Mapping[str, str], name: str, default: int) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise SettingsError(f"{name} must be a whole number.") from None
    if value < 1:
        raise SettingsError(f"{name} must be at least 1.")
    return value
