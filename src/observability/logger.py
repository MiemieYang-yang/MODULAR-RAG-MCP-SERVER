"""
Observability Logger Module - Structured Logging

This module provides logging functionality for the Modular RAG MCP Server.
Initially provides basic logging to stderr; will be enhanced in Phase F.
"""

import logging
import sys
from typing import Optional


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Get a logger instance.

    Args:
        name: Logger name. If None, returns the root logger.

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)

    # Configure if not already configured
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

    return logger


# Create default logger
logger = get_logger("rag_server")