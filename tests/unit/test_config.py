from __future__ import annotations

import os

import pytest

from recall.config import AppConfig, ConfigError, config_to_yaml, load_config, write_default_config


def test_defaults_match_spec():
    config = AppConfig()
    assert config.capture.interval_seconds == 5
    assert config.capture.enabled is False
    assert config.ocr.min_confidence == 0.5
    assert config.embedding.concurrency == 2
    assert config.retrieval.metric == "cosine"
    assert config.privacy.sensitive_content_policy == "skip"


def test_load_yaml_roundtrip(tmp_path):
    path = tmp_path / "config.yaml"
    original = AppConfig.model_validate({"capture": {"interval_seconds": 2.5}})
    path.write_text(config_to_yaml(original), encoding="utf-8")
    loaded = load_config(path)
    assert loaded.capture.interval_seconds == 2.5


def test_missing_explicit_config_is_error(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")


def test_invalid_config_reports_error(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("capture:\n  interval_seconds: -1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid configuration"):
        load_config(path)


def test_unknown_key_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("unknown_section:\n  x: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_non_cosine_metric_rejected():
    with pytest.raises(Exception):
        AppConfig.model_validate({"retrieval": {"metric": "l2"}})


def test_api_key_from_env_only(monkeypatch):
    monkeypatch.delenv("RECALL_EMBEDDING_API_KEY", raising=False)
    config = AppConfig()
    assert config.embedding.api_key is None
    monkeypatch.setenv("RECALL_EMBEDDING_API_KEY", "secret-token")
    assert config.embedding.api_key == "secret-token"


def test_write_default_config(tmp_path):
    target = tmp_path / "nested" / "config.yaml"
    path = write_default_config(target)
    assert path.exists()
    assert oct(os.stat(path).st_mode & 0o777) == "0o600"
    with pytest.raises(ConfigError):
        write_default_config(target)
    write_default_config(target, overwrite=True)
