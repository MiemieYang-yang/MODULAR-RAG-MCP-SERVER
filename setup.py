#!/usr/bin/env python3
"""
Setup script for Modular RAG MCP Server.

This setup script provides explicit package discovery for the project.
"""

from setuptools import find_packages, setup

setup(
    name="modular-rag-mcp-server",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
)