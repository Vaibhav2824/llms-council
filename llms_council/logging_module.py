"""Logging and tracing for LLMs Council framework.

Provides structured logging with context tracking for debugging and monitoring.
"""

import logging
import sys
from datetime import datetime
from functools import wraps
from pathlib import Path

from .config import get_config


class ContextualLogger:
    """Logger with execution context tracking."""

    def __init__(self, name: str):
        self.name = name
        self.logger = logging.getLogger(name)
        self._context_stack = []
        self._setup_logging()

    def _setup_logging(self):
        """Setup logging handlers based on config."""
        config = get_config()

        if not config.logging.enabled:
            self.logger.disabled = True
            return

        # Set level
        level = getattr(logging, config.logging.level, logging.INFO)
        self.logger.setLevel(level)

        # Remove existing handlers
        self.logger.handlers.clear()

        # Create formatter
        formatter = logging.Formatter(config.logging.format)

        # Add console handler
        if config.logging.console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            self.logger.addHandler(console_handler)

        # Add file handler
        if config.logging.file:
            Path(config.logging.file).parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(config.logging.file)
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)

    def push_context(self, context: str) -> None:
        """Push execution context onto stack."""
        self._context_stack.append(context)

    def pop_context(self) -> None:
        """Pop execution context from stack."""
        if self._context_stack:
            self._context_stack.pop()

    def get_context_string(self) -> str:
        """Get current context as string."""
        return " -> ".join(self._context_stack) if self._context_stack else ""

    def _format_message(self, message: str) -> str:
        """Add context to message."""
        context = self.get_context_string()
        if context:
            return f"[{context}] {message}"
        return message

    def debug(self, message: str, **kwargs) -> None:
        """Log debug message."""
        self.logger.debug(self._format_message(message), **kwargs)

    def info(self, message: str, **kwargs) -> None:
        """Log info message."""
        self.logger.info(self._format_message(message), **kwargs)

    def warning(self, message: str, **kwargs) -> None:
        """Log warning message."""
        self.logger.warning(self._format_message(message), **kwargs)

    def error(self, message: str, **kwargs) -> None:
        """Log error message."""
        self.logger.error(self._format_message(message), **kwargs)

    def critical(self, message: str, **kwargs) -> None:
        """Log critical message."""
        self.logger.critical(self._format_message(message), **kwargs)


def log_execution(logger: ContextualLogger):
    """Decorator to log function execution with context."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            context_name = f"{func.__module__}.{func.__name__}"
            logger.push_context(context_name)

            try:
                start_time = datetime.now()
                logger.debug(f"Starting execution with args={len(args)}, kwargs={len(kwargs)}")

                result = func(*args, **kwargs)

                elapsed = (datetime.now() - start_time).total_seconds()
                logger.debug(f"Completed successfully ({elapsed:.3f}s)")

                return result
            except Exception as e:
                logger.error(f"Failed with error: {str(e)}")
                raise
            finally:
                logger.pop_context()

        return wrapper
    return decorator


# Global logger instance
_global_logger: ContextualLogger | None = None


def get_logger(name: str = "llms_council") -> ContextualLogger:
    """Get logger instance."""
    global _global_logger
    if _global_logger is None:
        _global_logger = ContextualLogger(name)
    return _global_logger


def configure_logging(
    enabled: bool = True,
    level: str = "INFO",
    console: bool = True,
    file: str | None = None,
) -> ContextualLogger:
    """Configure logging programmatically."""
    config = get_config()
    config.logging.enabled = enabled
    config.logging.level = level
    config.logging.console = console
    config.logging.file = file

    logger = get_logger()
    logger._setup_logging()
    return logger
