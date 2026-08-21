"""
Smoke Tests - Import Verification

This module contains smoke tests that verify all major modules can be imported.
These tests serve as a basic sanity check that the project structure is correct.
"""

import pytest


class TestSmokeImports:
    """Smoke tests for package imports."""

    def test_import_core(self):
        """Test that core package can be imported."""
        import core

        assert core is not None

    def test_import_core_settings(self):
        """Test that core.settings module can be imported."""
        from core import settings

        assert settings is not None
        assert hasattr(settings, "Settings")
        assert hasattr(settings, "load_settings")

    def test_import_ingestion(self):
        """Test that ingestion package can be imported."""
        import ingestion

        assert ingestion is not None

    def test_import_libs(self):
        """Test that libs package can be imported."""
        import libs

        assert libs is not None

    def test_import_mcp_server(self):
        """Test that mcp_server package can be imported."""
        import mcp_server

        assert mcp_server is not None

    def test_import_observability(self):
        """Test that observability package can be imported."""
        import observability

        assert observability is not None

    def test_import_observability_logger(self):
        """Test that observability.logger module can be imported."""
        from observability import logger

        assert logger is not None
        assert hasattr(logger, "get_logger")


class TestModuleStructure:
    """Tests for module structure and basic functionality."""

    def test_settings_dataclass_exists(self):
        """Test that Settings dataclass can be instantiated."""
        from core.settings import Settings, LLMSettings, EmbeddingSettings

        # Create minimal settings object
        llm = LLMSettings(provider="test", model="test-model")
        embedding = EmbeddingSettings(provider="test", model="test-model")

        assert llm.provider == "test"
        assert embedding.provider == "test"

    def test_config_prompts_directory_exists(self):
        """Test that config/prompts directory exists and has files."""
        from pathlib import Path

        prompts_dir = Path(__file__).parent.parent.parent / "config" / "prompts"
        assert prompts_dir.exists(), f"Prompts directory not found: {prompts_dir}"

        # Check for expected prompt files
        expected_files = [
            "image_captioning.txt",
            "chunk_refinement.txt",
            "rerank.txt",
        ]

        for filename in expected_files:
            file_path = prompts_dir / filename
            assert file_path.exists(), f"Prompt file not found: {file_path}"


class TestPackageMetadata:
    """Tests for package metadata."""

    def test_pyproject_toml_exists(self):
        """Test that pyproject.toml exists."""
        from pathlib import Path

        pyproject_path = Path(__file__).parent.parent.parent / "pyproject.toml"
        assert pyproject_path.exists(), "pyproject.toml not found"

    def test_main_py_exists(self):
        """Test that main.py exists."""
        from pathlib import Path

        main_path = Path(__file__).parent.parent.parent / "main.py"
        assert main_path.exists(), "main.py not found"