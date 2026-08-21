"""
Configuration Loading Tests

This module tests the configuration loading and validation functionality.
"""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from core.settings import (
    EmbeddingSettings,
    LLMSettings,
    Settings,
    load_settings,
    validate_settings,
)


class TestLLMSettings:
    """Tests for LLMSettings dataclass."""

    def test_llm_settings_creation(self):
        """Test creating LLMSettings instance."""
        settings = LLMSettings(
            provider="openai",
            model="gpt-4",
            api_key="test-key",
        )
        assert settings.provider == "openai"
        assert settings.model == "gpt-4"
        assert settings.api_key == "test-key"

    def test_llm_settings_defaults(self):
        """Test LLMSettings default values."""
        settings = LLMSettings(provider="test", model="test-model")
        assert settings.temperature == 0.7
        assert settings.max_tokens == 2000


class TestEmbeddingSettings:
    """Tests for EmbeddingSettings dataclass."""

    def test_embedding_settings_creation(self):
        """Test creating EmbeddingSettings instance."""
        settings = EmbeddingSettings(
            provider="openai",
            model="text-embedding-3-small",
        )
        assert settings.provider == "openai"
        assert settings.model == "text-embedding-3-small"

    def test_embedding_settings_defaults(self):
        """Test EmbeddingSettings default values."""
        settings = EmbeddingSettings(provider="test", model="test-model")
        assert settings.batch_size == 100


class TestSettingsValidation:
    """Tests for settings validation."""

    def test_validate_missing_llm_provider(self):
        """Test validation fails when LLM provider is missing."""
        settings = Settings(
            llm=LLMSettings(provider="", model="test"),
            vision_llm=VisionLLMSettings(provider="test", model="test"),
            embedding=EmbeddingSettings(provider="test", model="test"),
            vector_store=VectorStoreSettings(backend="chroma"),
            retrieval=RetrievalSettings(),
            rerank=RerankSettings(),
            ingestion=IngestionSettings(),
            evaluation=EvaluationSettings(),
            observability=ObservabilitySettings(),
            dashboard=DashboardSettings(),
        )

        with pytest.raises(ValueError, match="llm.provider is required"):
            validate_settings(settings)

    def test_validate_missing_llm_model(self):
        """Test validation fails when LLM model is missing."""
        settings = Settings(
            llm=LLMSettings(provider="test", model=""),
            vision_llm=VisionLLMSettings(provider="test", model="test"),
            embedding=EmbeddingSettings(provider="test", model="test"),
            vector_store=VectorStoreSettings(backend="chroma"),
            retrieval=RetrievalSettings(),
            rerank=RerankSettings(),
            ingestion=IngestionSettings(),
            evaluation=EvaluationSettings(),
            observability=ObservabilitySettings(),
            dashboard=DashboardSettings(),
        )

        with pytest.raises(ValueError, match="llm.model is required"):
            validate_settings(settings)

    def test_validate_azure_missing_endpoint(self):
        """Test validation fails when Azure endpoint is missing."""
        settings = Settings(
            llm=LLMSettings(
                provider="azure",
                model="gpt-4",
                azure_endpoint="",
                api_key="test",
            ),
            vision_llm=VisionLLMSettings(provider="test", model="test"),
            embedding=EmbeddingSettings(provider="test", model="test"),
            vector_store=VectorStoreSettings(backend="chroma"),
            retrieval=RetrievalSettings(),
            rerank=RerankSettings(),
            ingestion=IngestionSettings(),
            evaluation=EvaluationSettings(),
            observability=ObservabilitySettings(),
            dashboard=DashboardSettings(),
        )

        with pytest.raises(ValueError, match="llm.azure_endpoint is required"):
            validate_settings(settings)

    def test_validate_embedding_provider(self):
        """Test validation fails when embedding provider is missing."""
        settings = Settings(
            llm=LLMSettings(provider="test", model="test"),
            vision_llm=VisionLLMSettings(provider="test", model="test"),
            embedding=EmbeddingSettings(provider="", model="test"),
            vector_store=VectorStoreSettings(backend="chroma"),
            retrieval=RetrievalSettings(),
            rerank=RerankSettings(),
            ingestion=IngestionSettings(),
            evaluation=EvaluationSettings(),
            observability=ObservabilitySettings(),
            dashboard=DashboardSettings(),
        )

        with pytest.raises(ValueError, match="embedding.provider is required"):
            validate_settings(settings)


class TestLoadSettings:
    """Tests for load_settings function."""

    def test_load_settings_file_not_found(self):
        """Test loading from non-existent file raises error."""
        with pytest.raises(FileNotFoundError):
            load_settings("/nonexistent/path/settings.yaml")

    def test_load_settings_valid_file(self):
        """Test loading from valid configuration file."""
        # Use the actual config file
        config_path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"

        if config_path.exists():
            # Set environment variables for Azure credentials
            old_endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
            old_key = os.environ.get("AZURE_OPENAI_API_KEY")

            os.environ["AZURE_OPENAI_ENDPOINT"] = "https://test.openai.azure.com/"
            os.environ["AZURE_OPENAI_API_KEY"] = "test-key"

            try:
                settings = load_settings(str(config_path))
                assert settings is not None
                assert isinstance(settings, Settings)
            finally:
                # Restore original environment variables
                if old_endpoint:
                    os.environ["AZURE_OPENAI_ENDPOINT"] = old_endpoint
                else:
                    os.environ.pop("AZURE_OPENAI_ENDPOINT", None)

                if old_key:
                    os.environ["AZURE_OPENAI_API_KEY"] = old_key
                else:
                    os.environ.pop("AZURE_OPENAI_API_KEY", None)
        else:
            pytest.skip("Config file not found")

    def test_load_settings_empty_file(self):
        """Test loading from empty file raises error."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("")
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Empty configuration file"):
                load_settings(temp_path)
        finally:
            os.unlink(temp_path)

    def test_load_settings_malformed_yaml(self):
        """Test loading from malformed YAML file raises error."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write("invalid: yaml: content: [")
            temp_path = f.name

        try:
            with pytest.raises(yaml.YAMLError):
                load_settings(temp_path)
        finally:
            os.unlink(temp_path)


class TestEnvironmentVariableResolution:
    """Tests for environment variable resolution."""

    def test_env_var_resolution(self):
        """Test that environment variables are resolved in config."""
        os.environ["TEST_VAR"] = "test_value"

        config_content = """
llm:
  provider: test
  model: test-model
  api_key: "${TEST_VAR}"
"""

        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            f.write(config_content)
            temp_path = f.name

        try:
            settings = load_settings(temp_path)
            assert settings.llm.api_key == "test_value"
        finally:
            os.unlink(temp_path)
            del os.environ["TEST_VAR"]


# Import additional settings classes for type annotations
from core.settings import (
    DashboardSettings,
    EvaluationSettings,
    IngestionSettings,
    ObservabilitySettings,
    RetrievalSettings,
    RerankSettings,
    VectorStoreSettings,
    VisionLLMSettings,
)