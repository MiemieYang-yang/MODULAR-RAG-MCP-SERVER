"""
Core Settings Module - Configuration Loading and Validation

This module provides the Settings dataclass and configuration loading functionality
for the Modular RAG MCP Server.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml


@dataclass
class LLMSettings:
    """LLM provider configuration."""

    provider: str
    model: str
    azure_endpoint: Optional[str] = None
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 2000


@dataclass
class VisionLLMSettings:
    """Vision LLM configuration for image processing."""

    provider: str
    model: str
    max_image_size: int = 2048


@dataclass
class EmbeddingSettings:
    """Embedding provider configuration."""

    provider: str
    model: str
    batch_size: int = 100


@dataclass
class VectorStoreSettings:
    """Vector store backend configuration."""

    backend: str
    persist_path: str = "./data/db/chroma"
    collection_name: str = "default"


@dataclass
class RetrievalSettings:
    """Retrieval engine configuration."""

    sparse_backend: str = "bm25"
    fusion_algorithm: str = "rrf"
    top_k_dense: int = 20
    top_k_sparse: int = 20
    top_k_final: int = 10


@dataclass
class RerankSettings:
    """Reranker configuration."""

    backend: str = "none"
    model: Optional[str] = None
    top_m: int = 30


@dataclass
class IngestionSettings:
    """Ingestion pipeline configuration."""

    chunk_size: int = 1000
    chunk_overlap: int = 200
    enable_chunk_refinement: bool = False
    enable_metadata_enrichment: bool = False
    enable_image_captioning: bool = False


@dataclass
class EvaluationSettings:
    """Evaluation configuration."""

    backends: List[str] = field(default_factory=lambda: ["custom"])
    golden_test_set: str = "./tests/fixtures/golden_test_set.json"


@dataclass
class ObservabilitySettings:
    """Observability and logging configuration."""

    enabled: bool = True
    log_file: str = "./logs/traces.jsonl"
    log_level: str = "INFO"


@dataclass
class DashboardSettings:
    """Dashboard configuration."""

    enabled: bool = True
    port: int = 8501
    traces_dir: str = "./logs"
    auto_refresh: bool = True
    refresh_interval: int = 5


@dataclass
class Settings:
    """
    Main configuration dataclass for the Modular RAG MCP Server.

    This class aggregates all configuration sections and provides
    a centralized configuration object.
    """

    llm: LLMSettings
    vision_llm: VisionLLMSettings
    embedding: EmbeddingSettings
    vector_store: VectorStoreSettings
    retrieval: RetrievalSettings
    rerank: RerankSettings
    ingestion: IngestionSettings
    evaluation: EvaluationSettings
    observability: ObservabilitySettings
    dashboard: DashboardSettings


def _resolve_env_vars(value: str) -> str:
    """
    Resolve environment variables in a string.

    Supports ${VAR_NAME} syntax for environment variable substitution.

    Args:
        value: String that may contain ${VAR_NAME} patterns

    Returns:
        String with environment variables resolved
    """
    if not isinstance(value, str):
        return value

    if "${" in value and "}" in value:
        start = value.find("${")
        end = value.find("}", start)
        var_name = value[start + 2 : end]
        env_value = os.getenv(var_name, "")
        return value[:start] + env_value + value[end + 1 :]

    return value


def _deep_resolve_env_vars(obj):
    """
    Recursively resolve environment variables in nested dictionaries.

    Args:
        obj: Dictionary or value to process

    Returns:
        Object with all environment variables resolved
    """
    if isinstance(obj, dict):
        return {k: _deep_resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, str):
        return _resolve_env_vars(obj)
    elif isinstance(obj, list):
        return [_deep_resolve_env_vars(item) for item in obj]
    return obj


def validate_settings(settings: Settings) -> None:
    """
    Validate that required configuration fields are present.

    This function performs fail-fast validation of critical settings,
    ensuring that necessary configuration is provided before the server starts.

    Args:
        settings: Settings object to validate

    Raises:
        ValueError: If required fields are missing or invalid
    """
    errors = []

    # Validate LLM settings
    if not settings.llm.provider:
        errors.append("llm.provider is required")
    if not settings.llm.model:
        errors.append("llm.model is required")

    # Validate provider-specific requirements
    if settings.llm.provider == "azure":
        if not settings.llm.azure_endpoint:
            errors.append("llm.azure_endpoint is required for Azure provider")
        if not settings.llm.api_key:
            errors.append("llm.api_key is required for Azure provider")

    # Validate embedding settings
    if not settings.embedding.provider:
        errors.append("embedding.provider is required")
    if not settings.embedding.model:
        errors.append("embedding.model is required")

    # Validate vector store settings
    if not settings.vector_store.backend:
        errors.append("vector_store.backend is required")

    if errors:
        raise ValueError(
            "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )


def load_settings(config_path: str) -> Settings:
    """
    Load settings from a YAML configuration file.

    This function reads the configuration file, resolves environment variables,
    constructs a Settings object, and validates it.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        Settings object with loaded configuration

    Raises:
        FileNotFoundError: If the configuration file doesn't exist
        ValueError: If required fields are missing or invalid
        yaml.YAMLError: If the YAML file is malformed
    """
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    # Read YAML file
    with open(path, "r", encoding="utf-8") as f:
        config_dict = yaml.safe_load(f)

    if not config_dict:
        raise ValueError(f"Empty configuration file: {config_path}")

    # Resolve environment variables
    config_dict = _deep_resolve_env_vars(config_dict)

    # Build Settings object
    try:
        llm_config = config_dict.get("llm", {})
        settings = Settings(
            llm=LLMSettings(
                provider=llm_config.get("provider", ""),
                model=llm_config.get("model", ""),
                azure_endpoint=llm_config.get("azure_endpoint"),
                api_key=llm_config.get("api_key"),
                api_version=llm_config.get("api_version"),
                temperature=llm_config.get("temperature", 0.7),
                max_tokens=llm_config.get("max_tokens", 2000),
            ),
            vision_llm=VisionLLMSettings(
                provider=config_dict.get("vision_llm", {}).get("provider", "azure"),
                model=config_dict.get("vision_llm", {}).get("model", "gpt-4o"),
                max_image_size=config_dict.get("vision_llm", {}).get(
                    "max_image_size", 2048
                ),
            ),
            embedding=EmbeddingSettings(
                provider=config_dict.get("embedding", {}).get("provider", "openai"),
                model=config_dict.get("embedding", {}).get(
                    "model", "text-embedding-3-small"
                ),
                batch_size=config_dict.get("embedding", {}).get("batch_size", 100),
            ),
            vector_store=VectorStoreSettings(
                backend=config_dict.get("vector_store", {}).get("backend", "chroma"),
                persist_path=config_dict.get("vector_store", {}).get(
                    "persist_path", "./data/db/chroma"
                ),
                collection_name=config_dict.get("vector_store", {}).get(
                    "collection_name", "default"
                ),
            ),
            retrieval=RetrievalSettings(
                sparse_backend=config_dict.get("retrieval", {}).get(
                    "sparse_backend", "bm25"
                ),
                fusion_algorithm=config_dict.get("retrieval", {}).get(
                    "fusion_algorithm", "rrf"
                ),
                top_k_dense=config_dict.get("retrieval", {}).get("top_k_dense", 20),
                top_k_sparse=config_dict.get("retrieval", {}).get("top_k_sparse", 20),
                top_k_final=config_dict.get("retrieval", {}).get("top_k_final", 10),
            ),
            rerank=RerankSettings(
                backend=config_dict.get("rerank", {}).get("backend", "none"),
                model=config_dict.get("rerank", {}).get("model"),
                top_m=config_dict.get("rerank", {}).get("top_m", 30),
            ),
            ingestion=IngestionSettings(
                chunk_size=config_dict.get("ingestion", {}).get("chunk_size", 1000),
                chunk_overlap=config_dict.get("ingestion", {}).get(
                    "chunk_overlap", 200
                ),
                enable_chunk_refinement=config_dict.get("ingestion", {}).get(
                    "enable_chunk_refinement", False
                ),
                enable_metadata_enrichment=config_dict.get("ingestion", {}).get(
                    "enable_metadata_enrichment", False
                ),
                enable_image_captioning=config_dict.get("ingestion", {}).get(
                    "enable_image_captioning", False
                ),
            ),
            evaluation=EvaluationSettings(
                backends=config_dict.get("evaluation", {}).get(
                    "backends", ["custom"]
                ),
                golden_test_set=config_dict.get("evaluation", {}).get(
                    "golden_test_set", "./tests/fixtures/golden_test_set.json"
                ),
            ),
            observability=ObservabilitySettings(
                enabled=config_dict.get("observability", {}).get("enabled", True),
                log_file=config_dict.get("observability", {}).get(
                    "log_file", "./logs/traces.jsonl"
                ),
                log_level=config_dict.get("observability", {}).get(
                    "log_level", "INFO"
                ),
            ),
            dashboard=DashboardSettings(
                enabled=config_dict.get("dashboard", {}).get("enabled", True),
                port=config_dict.get("dashboard", {}).get("port", 8501),
                traces_dir=config_dict.get("dashboard", {}).get("traces_dir", "./logs"),
                auto_refresh=config_dict.get("dashboard", {}).get(
                    "auto_refresh", True
                ),
                refresh_interval=config_dict.get("dashboard", {}).get(
                    "refresh_interval", 5
                ),
            ),
        )

        # Validate settings
        validate_settings(settings)

        return settings

    except KeyError as e:
        raise ValueError(f"Missing required configuration key: {e}") from e