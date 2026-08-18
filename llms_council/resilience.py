"""Error handling, retries, and resilience for LLMs Council framework."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import TypeVar

T = TypeVar('T')


@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_attempts: int = 3
    initial_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True


class RetryableError(Exception):
    """Base exception for retryable errors."""
    pass


class RateLimitError(RetryableError):
    """Raised when rate limit is hit."""
    pass


class TemporaryError(RetryableError):
    """Raised for temporary/transient errors."""
    pass


class PermanentError(Exception):
    """Base exception for non-retryable errors."""
    pass


def with_retries(
    max_attempts: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retryable_exceptions: tuple = (RetryableError, TimeoutError),
):
    """Decorator to add retry logic to functions.

    Args:
        max_attempts: Maximum number of attempts
        initial_delay: Initial delay between retries (seconds)
        max_delay: Maximum delay between retries (seconds)
        exponential_base: Base for exponential backoff
        jitter: Whether to add random jitter to delays
        retryable_exceptions: Tuple of exceptions to retry on
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            import random

            last_exception: Exception | None = None

            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_exception = e

                    if attempt >= max_attempts:
                        break

                    # Calculate delay with exponential backoff
                    delay = min(
                        initial_delay * (exponential_base ** (attempt - 1)),
                        max_delay
                    )

                    # Add jitter
                    if jitter:
                        delay *= (0.5 + random.random())

                    time.sleep(delay)
                except Exception:
                    # Non-retryable exception, re-raise immediately
                    raise

            # All retries exhausted
            if last_exception:
                raise last_exception
            else:
                raise RuntimeError("Retries exhausted but no exception captured")

        return wrapper
    return decorator


class CircuitBreaker:
    """Circuit breaker pattern for failing operations."""

    def __init__(self,
                 failure_threshold: int = 5,
                 recovery_timeout: float = 60.0,
                 expected_exceptions: tuple = (Exception,)):
        """Initialize circuit breaker.

        Args:
            failure_threshold: Number of failures before opening circuit
            recovery_timeout: Seconds before attempting recovery
            expected_exceptions: Tuple of expected exceptions
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exceptions = expected_exceptions

        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: float | None = None
        self.state = "closed"  # closed, open, half-open

    def is_available(self) -> bool:
        """Check if operation is available."""
        if self.state == "closed":
            return True
        elif self.state == "open":
            # Check if recovery timeout has passed
            if time.time() - self.last_failure_time >= self.recovery_timeout:
                self.state = "half-open"
                return True
            return False
        else:  # half-open
            return True

    def record_success(self) -> None:
        """Record successful operation."""
        self.failure_count = 0
        self.success_count += 1

        if self.state == "half-open":
            self.state = "closed"

    def record_failure(self) -> None:
        """Record failed operation."""
        self.failure_count += 1
        self.last_failure_time = time.time()

        if self.failure_count >= self.failure_threshold:
            self.state = "open"

    def call(self, func: Callable[..., T], *args, **kwargs) -> T:
        """Call function with circuit breaker protection."""
        if not self.is_available():
            raise RuntimeError(f"Circuit breaker is {self.state}")

        try:
            result = func(*args, **kwargs)
            self.record_success()
            return result
        except self.expected_exceptions:
            self.record_failure()
            raise


def with_circuit_breaker(
    failure_threshold: int = 5,
    recovery_timeout: float = 60.0,
    expected_exceptions: tuple = (Exception,)
):
    """Decorator to add circuit breaker to functions."""
    breaker = CircuitBreaker(
        failure_threshold=failure_threshold,
        recovery_timeout=recovery_timeout,
        expected_exceptions=expected_exceptions
    )

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            return breaker.call(func, *args, **kwargs)

        return wrapper
    return decorator


class ErrorContext:
    """Context manager for detailed error handling."""

    def __init__(self, operation_name: str, logger=None):
        self.operation_name = operation_name
        self.logger = logger
        self.start_time = time.time()

    def __enter__(self):
        if self.logger:
            self.logger.info(f"Starting operation: {self.operation_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = time.time() - self.start_time

        if exc_type is None:
            if self.logger:
                self.logger.info(f"Completed {self.operation_name} in {elapsed:.3f}s")
        else:
            if self.logger:
                self.logger.error(
                    f"Failed {self.operation_name} after {elapsed:.3f}s: {exc_val}"
                )

        return False  # Don't suppress exceptions
