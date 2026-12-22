from __future__ import annotations

from pathlib import Path

import pytest

from ai_api_unified.util.env_settings import EnvSettings
from ai_api_unified.util.utils import is_hex_enabled


def test_get_setting_reads_model_extra_for_undeclared_values() -> None:
    """
    Undeclared settings captured in model_extra should resolve before os.environ.
    """
    settings: EnvSettings = EnvSettings.model_validate(
        {"UNDECLARED_EXTRA_SETTING": "from-model-extra"}
    )

    assert settings.model_extra is not None
    assert settings.model_extra["UNDECLARED_EXTRA_SETTING"] == "from-model-extra"
    assert settings.get_setting("UNDECLARED_EXTRA_SETTING") == "from-model-extra"


def test_get_setting_uses_default_when_declared_field_is_unset() -> None:
    """
    Declared optional settings should still honor explicit fallback defaults when unset.
    """
    settings: EnvSettings = EnvSettings()

    assert (
        settings.get_setting("COMPLETIONS_ENGINE", "google-gemini") == "google-gemini"
    )


def test_get_setting_reads_declared_values_from_env_file(tmp_path: Path) -> None:
    """Declared settings should load from .env files and be returned by get_setting."""
    env_file: Path = tmp_path / ".env"
    env_file.write_text("GOOGLE_AUTH_METHOD=api_key\n", encoding="utf-8")

    settings: EnvSettings = EnvSettings(_env_file=env_file)

    assert settings.get_setting("GOOGLE_AUTH_METHOD") == "api_key"


def test_is_hex_enabled_reads_env_file_value(monkeypatch, tmp_path: Path) -> None:
    """Hex detection should honor values loaded from a local .env file."""
    monkeypatch.delenv("IS_HEX_ENABLED", raising=False)
    env_file: Path = tmp_path / ".env"
    env_file.write_text("IS_HEX_ENABLED=true\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    assert is_hex_enabled() is True


GOOGLE_STANDARD_KEYS: tuple[str, ...] = (
    "GOOGLE_AUTH_METHOD",
    "GOOGLE_PROJECT_ID",
    "GOOGLE_LOCATION",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
)


def _clear_google_env(monkeypatch, tmp_path: Path) -> None:
    for str_key in GOOGLE_STANDARD_KEYS:
        monkeypatch.delenv(str_key, raising=False)
    # No models.json and no .env leak into the test.
    monkeypatch.setenv("AI_MODELS_CONFIG", "")
    monkeypatch.chdir(tmp_path)


def test_google_standard_vertex_variables_fill_unset_library_settings(
    monkeypatch, tmp_path: Path
) -> None:
    """GKE Workload Identity variables select Vertex with project and location."""
    _clear_google_env(monkeypatch, tmp_path)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "True")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "std-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")

    settings: EnvSettings = EnvSettings()

    assert settings.get_setting("GOOGLE_AUTH_METHOD") == "service_account"
    assert settings.get_setting("GOOGLE_PROJECT_ID") == "std-project"
    assert settings.get_setting("GOOGLE_LOCATION") == "us-central1"


def test_google_library_variables_win_over_standard_ones(
    monkeypatch, tmp_path: Path
) -> None:
    """The library's own variables beat Google's standard ones."""
    _clear_google_env(monkeypatch, tmp_path)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "std-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setenv("GOOGLE_AUTH_METHOD", "api_key")
    monkeypatch.setenv("GOOGLE_PROJECT_ID", "own-project")
    monkeypatch.setenv("GOOGLE_LOCATION", "global")

    settings: EnvSettings = EnvSettings()

    assert settings.get_setting("GOOGLE_AUTH_METHOD") == "api_key"
    assert settings.get_setting("GOOGLE_PROJECT_ID") == "own-project"
    assert settings.get_setting("GOOGLE_LOCATION") == "global"


def test_google_standard_variables_unset_change_nothing(
    monkeypatch, tmp_path: Path
) -> None:
    """With no standard variables, the defaults apply as before."""
    _clear_google_env(monkeypatch, tmp_path)

    settings: EnvSettings = EnvSettings()

    assert settings.get_setting("GOOGLE_AUTH_METHOD", "api_key") == "api_key"
    assert settings.get_setting("GOOGLE_PROJECT_ID", "") == ""
    assert settings.get_setting("GOOGLE_LOCATION") is None


@pytest.mark.parametrize("str_value", ["false", "0", "", "no"])
def test_google_use_vertexai_not_true_keeps_default_method(
    monkeypatch, tmp_path: Path, str_value: str
) -> None:
    """Only true or 1 selects Vertex; any other value leaves the default."""
    _clear_google_env(monkeypatch, tmp_path)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", str_value)

    assert EnvSettings().get_setting("GOOGLE_AUTH_METHOD", "api_key") == "api_key"


def test_google_standard_variables_read_from_env_file(
    monkeypatch, tmp_path: Path
) -> None:
    """A .env file supplies the standard variables too."""
    _clear_google_env(monkeypatch, tmp_path)
    env_file: Path = tmp_path / ".env"
    env_file.write_text(
        "GOOGLE_GENAI_USE_VERTEXAI=1\nGOOGLE_CLOUD_PROJECT=file-project\n",
        encoding="utf-8",
    )

    settings: EnvSettings = EnvSettings(_env_file=env_file)

    assert settings.get_setting("GOOGLE_AUTH_METHOD") == "service_account"
    assert settings.get_setting("GOOGLE_PROJECT_ID") == "file-project"


def test_google_models_json_beats_standard_variables(
    monkeypatch, tmp_path: Path
) -> None:
    """providers.google in models.json is the library's own setting and wins."""
    _clear_google_env(monkeypatch, tmp_path)
    monkeypatch.setenv(
        "AI_MODELS_CONFIG",
        '{"providers": {"google": {"project_id": "file-project"}}}',
    )
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "std-project")

    assert EnvSettings().get_setting("GOOGLE_PROJECT_ID") == "file-project"
