#!/usr/bin/env python3
"""
Modular RAG MCP Server - Main Entry Point

This module serves as the entry point for the MCP Server.
It initializes the server and starts listening for MCP protocol messages.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.core.settings import load_settings


def main():
    """
    Main entry point for the MCP Server.

    Loads configuration and starts the server.
    """
    # Load settings from config/settings.yaml
    config_path = project_root / "config" / "settings.yaml"

    try:
        settings = load_settings(str(config_path))
        print(f"Configuration loaded successfully from {config_path}")
        print(f"LLM Provider: {settings.llm.provider}")
        print(f"Embedding Provider: {settings.embedding.provider}")
        print(f"Vector Store: {settings.vector_store.backend}")
    except Exception as e:
        print(f"Error loading configuration: {e}", file=sys.stderr)
        sys.exit(1)

    # MCP Server implementation will be added in Phase E
    print("MCP Server placeholder - implementation coming in Phase E")


if __name__ == "__main__":
    main()