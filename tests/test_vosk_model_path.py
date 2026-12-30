"""Tests for portable Vosk model path configuration and precedence."""

from pathlib import Path
from unittest.mock import MagicMock

import adam.audio as adam_audio
import adam.config as adam_config
from adam.audio import WakeWordDetector
from adam.config import Settings, get_default_vosk_model_path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _isolate_env_file(monkeypatch, tmp_path: Path, content: str = "") -> Path:
    env_file = tmp_path / ".env"
    env_file.write_text(content, encoding="utf-8")
    monkeypatch.setattr(adam_config, "ENV_FILE", env_file)
    return env_file


def test_portable_default_uses_path_home(monkeypatch):
    fake_home = Path("C:/Users/example_user")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    expected = str(fake_home / ".cache" / "vosk" / "vosk-model-small-en-us-0.15")
    assert get_default_vosk_model_path() == expected
    assert isinstance(get_default_vosk_model_path(), str)
    assert "dravi" not in expected.lower()


def test_settings_reload_default_and_env_override(monkeypatch, tmp_path):
    _isolate_env_file(monkeypatch, tmp_path)
    fake_home = tmp_path / "portable_home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    expected_default = str(fake_home / ".cache" / "vosk" / "vosk-model-small-en-us-0.15")

    orig_path = Settings.VOSK_MODEL_PATH
    try:
        # Unset -> portable default
        monkeypatch.delenv("VOSK_MODEL_PATH", raising=False)
        Settings.reload()
        assert Settings.VOSK_MODEL_PATH == expected_default
        assert isinstance(Settings.VOSK_MODEL_PATH, str)

        # Empty / whitespace (matching .env.example) -> portable default
        monkeypatch.setenv("VOSK_MODEL_PATH", "")
        Settings.reload()
        assert Settings.VOSK_MODEL_PATH == expected_default

        monkeypatch.setenv("VOSK_MODEL_PATH", "   ")
        Settings.reload()
        assert Settings.VOSK_MODEL_PATH == expected_default

        # Explicit environment override -> trimmed override value
        custom_model = str(tmp_path / "models" / "vosk-custom")
        monkeypatch.setenv("VOSK_MODEL_PATH", f"  {custom_model}  ")
        Settings.reload()
        assert Settings.VOSK_MODEL_PATH == custom_model

        # Clearing env var and reloading reverts to portable default
        monkeypatch.delenv("VOSK_MODEL_PATH", raising=False)
        Settings.reload()
        assert Settings.VOSK_MODEL_PATH == expected_default
    finally:
        Settings.VOSK_MODEL_PATH = orig_path


def test_settings_reload_reads_vosk_path_from_dotenv(monkeypatch, tmp_path):
    env_model_path = str(tmp_path / "dotenv_vosk_model")
    _isolate_env_file(monkeypatch, tmp_path, content=f"VOSK_MODEL_PATH={env_model_path}\n")
    monkeypatch.delenv("VOSK_MODEL_PATH", raising=False)

    orig_path = Settings.VOSK_MODEL_PATH
    try:
        Settings.reload()
        assert Settings.VOSK_MODEL_PATH == env_model_path
    finally:
        monkeypatch.delenv("VOSK_MODEL_PATH", raising=False)
        Settings.VOSK_MODEL_PATH = orig_path


def test_wake_word_detector_model_path_precedence(monkeypatch, tmp_path):
    _isolate_env_file(monkeypatch, tmp_path)
    fake_home = tmp_path / "voice_user"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    expected_default = str(fake_home / ".cache" / "vosk" / "vosk-model-small-en-us-0.15")

    fake_model_cls = MagicMock(return_value=object())
    monkeypatch.setattr(adam_audio.vosk, "Model", fake_model_cls)

    orig_path = Settings.VOSK_MODEL_PATH
    try:
        # 1. Portable default when neither arg nor env is set
        monkeypatch.delenv("VOSK_MODEL_PATH", raising=False)
        d_default = WakeWordDetector()
        assert d_default.model_path == expected_default
        assert isinstance(d_default.model_path, str)
        fake_model_cls.assert_called_with(expected_default)

        # 2. Environment/Settings value overrides portable default
        env_model = str(tmp_path / "env_vosk")
        monkeypatch.setenv("VOSK_MODEL_PATH", env_model)
        d_env = WakeWordDetector()
        assert d_env.model_path == env_model
        assert isinstance(d_env.model_path, str)
        fake_model_cls.assert_called_with(env_model)

        # 3. Blank explicit arg falls through to configured Settings/env value
        d_blank_arg = WakeWordDetector(model_path="   ")
        assert d_blank_arg.model_path == env_model
        fake_model_cls.assert_called_with(env_model)

        # 4. Explicit str constructor arg overrides env and default
        explicit_model = str(tmp_path / "explicit_vosk")
        d_explicit = WakeWordDetector(model_path=explicit_model)
        assert d_explicit.model_path == explicit_model
        assert isinstance(d_explicit.model_path, str)
        fake_model_cls.assert_called_with(explicit_model)

        # 5. Explicit Path constructor arg is coerced cleanly to str
        explicit_path_obj = tmp_path / "explicit_pathlib_vosk"
        d_path_obj = WakeWordDetector(model_path=explicit_path_obj)
        assert d_path_obj.model_path == str(explicit_path_obj)
        assert isinstance(d_path_obj.model_path, str)
        fake_model_cls.assert_called_with(str(explicit_path_obj))

        # 6. Blank Settings.VOSK_MODEL_PATH without ENV_FILE falls back to portable default
        monkeypatch.setattr(adam_config, "ENV_FILE", tmp_path / "missing.env")
        Settings.VOSK_MODEL_PATH = "   "
        d_blank_setting = WakeWordDetector()
        assert d_blank_setting.model_path == expected_default
        fake_model_cls.assert_called_with(expected_default)
    finally:
        Settings.VOSK_MODEL_PATH = orig_path


def test_no_hardcoded_personal_user_path_in_config_or_audio():
    for rel_path in ("adam/config.py", "adam/audio.py"):
        content = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        assert "dravi" not in content.lower(), f"Hardcoded user path found in {rel_path}"
        assert r"C:\Users\dravi" not in content, f"Hardcoded user path found in {rel_path}"
