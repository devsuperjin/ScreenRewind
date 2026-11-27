"""Typed application configuration loaded from YAML with env overrides.

Secrets are never stored in YAML: the API key is read from the environment
variable named by ``embedding.api_key_env``.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing or invalid."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class CaptureConfig(_Model):
    enabled: bool = False
    backend: str = "auto"  # auto | x11 | wayland | mock
    interval_seconds: float = Field(5.0, gt=0)
    keyframe_interval_seconds: float = Field(60.0, gt=0)
    max_queue_size: int = Field(4, ge=1)
    monitors: list[str] = Field(default_factory=list)  # empty -> all monitors
    image_scale: float = Field(1.0, gt=0, le=1)


class OCRConfig(_Model):
    enabled: bool = True
    engine: str = "rapidocr"
    provider: str = "cpu"
    languages: list[str] = Field(default_factory=lambda: ["zh", "en"])
    workers: int = Field(1, ge=1)
    min_confidence: float = Field(0.5, ge=0, le=1)
    max_retries: int = Field(3, ge=0)


class EmbeddingConfig(_Model):
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key_env: str = "RECALL_EMBEDDING_API_KEY"
    model: str = "Qwen/Qwen3-VL-Embedding-8B"
    model_revision: str = "unknown"
    timeout_seconds: float = Field(60.0, gt=0)
    concurrency: int = Field(2, ge=1)
    max_retries: int = Field(5, ge=0)
    max_image_pixels: int = Field(1048576, gt=0)
    normalize: bool = True
    verify_tls: bool = True

    @property
    def api_key(self) -> str | None:
        return os.environ.get(self.api_key_env) or None


class DeduplicationConfig(_Model):
    exact_hash: bool = True
    perceptual_hash: bool = True
    phash_threshold: int = Field(4, ge=0, le=64)
    ocr_aware: bool = True
    semantic_enabled: bool = False
    semantic_threshold: float = Field(0.98, ge=0, le=1)
    time_window_seconds: float = Field(60, gt=0)


class StorageConfig(_Model):
    retention_days: int = Field(30, ge=0)
    quota_gb: float = Field(20, gt=0)
    image_format: str = "webp"
    image_quality: int = Field(85, ge=1, le=100)
    thumbnail_width: int = Field(320, ge=16)
    data_dir: str | None = None


class RetrievalConfig(_Model):
    metric: str = "cosine"
    top_k: int = Field(20, ge=1, le=200)
    index_type: str = "flat"  # flat | ivf_pq


class PrivacyConfig(_Model):
    require_consent: bool = True
    pause_on_screen_lock: bool = True
    sensitive_content_policy: str = "skip"  # skip | redact
    excluded_applications: list[str] = Field(default_factory=list)
    excluded_window_patterns: list[str] = Field(default_factory=list)


class LoggingConfig(_Model):
    level: str = "INFO"
    log_sensitive_payloads: bool = False


class AppConfig(_Model):
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    deduplication: DeduplicationConfig = Field(default_factory=DeduplicationConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @field_validator("retrieval")
    @classmethod
    def _check_metric(cls, value: RetrievalConfig) -> RetrievalConfig:
        if value.metric != "cosine":
            raise ValueError("only cosine metric is supported")
        if value.index_type not in ("flat", "ivf_pq"):
            raise ValueError("index_type must be 'flat' or 'ivf_pq'")
        return value

    def data_path(self) -> Path:
        from recall.utils.paths import data_dir

        if self.storage.data_dir:
            return Path(self.storage.data_dir).expanduser().resolve()
        return data_dir()


def parse_config(raw: dict) -> AppConfig:
    try:
        return AppConfig.model_validate(raw or {})
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration: {exc}") from exc


def load_config(path: Path | str | None = None) -> AppConfig:
    """Load YAML config; a missing default file yields built-in defaults."""
    from recall.utils.paths import default_config_path

    config_path = Path(path).expanduser() if path else default_config_path()
    if not config_path.exists():
        if path is not None:
            raise ConfigError(f"configuration file not found: {config_path}")
        return AppConfig()
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read configuration {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"configuration root must be a mapping: {config_path}")
    return parse_config(raw)


def config_to_yaml(config: AppConfig) -> str:
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)


def write_default_config(path: Path | None = None, *, overwrite: bool = False) -> Path:
    from recall.utils.paths import default_config_path

    target = path or default_config_path()
    if target.exists() and not overwrite:
        raise ConfigError(f"configuration already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(config_to_yaml(AppConfig()), encoding="utf-8")
    target.chmod(0o600)
    return target
