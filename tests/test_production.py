"""
Tests for Phase 2 Production Readiness Features

Tests configuration, logging, metrics, error handling, rate limiting, and caching.
"""

import json
import time

import pytest

from llms_council.caching import Cache, MemoryCache, with_cache
from llms_council.config import FrameworkConfig, get_config, set_config
from llms_council.logging_module import ContextualLogger, configure_logging
from llms_council.metrics import ExecutionMetrics, PerformanceTracker, track_performance
from llms_council.rate_limiting import RateLimiter, SlidingWindowLimiter, TokenBucketLimiter
from llms_council.resilience import (
    CircuitBreaker,
    RetryableError,
    with_retries,
)

# ===== Configuration Tests =====

class TestConfiguration:
    """Test configuration management."""

    def test_default_config(self):
        """Test default configuration."""
        config = FrameworkConfig()
        assert config.llm.model == "mock"
        assert config.llm.temperature == 0.7
        assert config.cache.enabled is True
        assert config.logging.level == "INFO"

    def test_config_modification(self):
        """Test modifying configuration."""
        config = FrameworkConfig()
        config.llm.model = "gpt-4"
        config.llm.temperature = 0.5

        assert config.llm.model == "gpt-4"
        assert config.llm.temperature == 0.5

    def test_config_to_dict(self):
        """Test converting config to dict."""
        config = FrameworkConfig()
        config_dict = config.to_dict()

        assert 'llm' in config_dict
        assert 'cache' in config_dict
        assert config_dict['llm']['model'] == "mock"

    def test_config_to_json(self):
        """Test converting config to JSON."""
        config = FrameworkConfig()
        json_str = config.to_json()

        data = json.loads(json_str)
        assert 'llm' in data
        assert data['llm']['model'] == "mock"

    def test_config_save_and_load(self, tmp_path):
        """Test saving and loading configuration."""
        config = FrameworkConfig()
        config.llm.model = "gpt-4"
        config.llm.temperature = 0.3

        # Save
        config_file = tmp_path / "config.json"
        config.save(str(config_file))
        assert config_file.exists()

        # Load
        loaded_config = FrameworkConfig.from_file(str(config_file))
        assert loaded_config.llm.model == "gpt-4"
        assert loaded_config.llm.temperature == 0.3

    def test_global_config(self):
        """Test global configuration instance."""
        config = FrameworkConfig()
        config.llm.model = "custom"
        set_config(config)

        retrieved = get_config()
        assert retrieved.llm.model == "custom"


# ===== Logging Tests =====

class TestLogging:
    """Test logging system."""

    def test_logger_creation(self):
        """Test creating logger."""
        logger = ContextualLogger("test")
        assert logger.name == "test"

    def test_context_stack(self):
        """Test context stack management."""
        logger = ContextualLogger("test")

        logger.push_context("operation1")
        assert "operation1" in logger.get_context_string()

        logger.push_context("operation2")
        assert "operation1" in logger.get_context_string()
        assert "operation2" in logger.get_context_string()

        logger.pop_context()
        assert "operation1" in logger.get_context_string()
        assert "operation2" not in logger.get_context_string()

    def test_format_message_with_context(self):
        """Test message formatting with context."""
        logger = ContextualLogger("test")
        logger.push_context("test_op")

        formatted = logger._format_message("Test message")
        assert "[test_op]" in formatted
        assert "Test message" in formatted

    def test_configure_logging(self):
        """Test logging configuration."""
        logger = configure_logging(
            enabled=True,
            level="DEBUG",
            console=True,
            file=None
        )
        assert logger.logger.level == 10  # DEBUG


# ===== Metrics Tests =====

class TestMetrics:
    """Test performance metrics."""

    def test_execution_metrics(self):
        """Test execution metrics."""
        from datetime import datetime

        start = datetime.now()
        metric = ExecutionMetrics(
            function_name="test_func",
            start_time=start
        )

        metric.complete("success")
        assert metric.status == "success"
        assert metric.end_time is not None
        assert metric.duration_seconds >= 0

    def test_performance_tracker(self):
        """Test performance tracking."""
        tracker = PerformanceTracker()

        metric = tracker.start_tracking("test_func")
        time.sleep(0.01)
        tracker.end_tracking(metric, "success")

        report = tracker.get_report()
        assert report.total_executions == 1
        assert report.successful_executions == 1
        assert report.total_duration > 0
        assert report.avg_duration > 0

    def test_tracker_statistics(self):
        """Test tracker statistics calculation."""
        tracker = PerformanceTracker()

        for i in range(3):
            metric = tracker.start_tracking(f"func_{i}")
            time.sleep(0.01)
            tracker.end_tracking(metric, "success")

        report = tracker.get_report()
        assert report.total_executions == 3
        assert report.avg_duration > 0
        assert report.max_duration >= report.min_duration


# ===== Error Handling Tests =====

class TestErrorHandling:
    """Test error handling and retries."""

    def test_retry_success(self):
        """Test successful retry."""
        call_count = 0

        @with_retries(max_attempts=3, initial_delay=0.01)
        def success_operation():
            nonlocal call_count
            call_count += 1
            return "success"

        result = success_operation()
        assert result == "success"
        assert call_count == 1

    def test_retry_after_failures(self):
        """Test retrying after transient failures."""
        call_count = 0

        @with_retries(
            max_attempts=3,
            initial_delay=0.01,
            retryable_exceptions=(RetryableError,)
        )
        def flaky_operation():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RetryableError("Temporary failure")
            return "success"

        result = flaky_operation()
        assert result == "success"
        assert call_count == 3

    def test_circuit_breaker_closed_state(self):
        """Test circuit breaker in closed state."""
        breaker = CircuitBreaker(failure_threshold=2)

        def test_func():
            return "success"

        result = breaker.call(test_func)
        assert result == "success"
        assert breaker.state == "closed"

    def test_circuit_breaker_opens(self):
        """Test circuit breaker opening after failures."""
        breaker = CircuitBreaker(failure_threshold=2)

        def failing_func():
            raise ValueError("Failure")

        # First failure
        with pytest.raises(ValueError):
            breaker.call(failing_func)
        assert breaker.failure_count == 1

        # Second failure - opens circuit
        with pytest.raises(ValueError):
            breaker.call(failing_func)
        assert breaker.state == "open"

        # Further calls rejected
        with pytest.raises(RuntimeError):
            breaker.call(failing_func)


# ===== Rate Limiting Tests =====

class TestRateLimiting:
    """Test rate limiting."""

    def test_token_bucket_allows_requests(self):
        """Test token bucket allows requests."""
        limiter = TokenBucketLimiter(requests_per_minute=60, burst_size=5)

        # Should allow burst
        for _ in range(5):
            assert limiter.allow_request() is True

        # Should deny after burst exhausted
        assert limiter.allow_request() is False

    def test_token_bucket_refills(self):
        """Test token bucket refills over time."""
        limiter = TokenBucketLimiter(requests_per_minute=120, burst_size=2)

        # Use up burst
        limiter.allow_request()
        limiter.allow_request()
        assert limiter.allow_request() is False

        # Wait for refill (1 token per 0.5 seconds at 120 req/min)
        time.sleep(0.6)
        assert limiter.allow_request() is True

    def test_sliding_window_limiter(self):
        """Test sliding window rate limiter."""
        limiter = SlidingWindowLimiter(requests_per_minute=5)

        # Allow 5 requests
        for _ in range(5):
            assert limiter.allow_request() is True

        # Deny 6th
        assert limiter.allow_request() is False

    def test_rate_limiter_stats(self):
        """Test rate limiter statistics."""
        limiter = RateLimiter(requests_per_minute=10)

        for _ in range(5):
            limiter.allow_request()

        stats = limiter.get_stats()
        assert stats.requests_allowed > 0


# ===== Caching Tests =====

class TestCaching:
    """Test caching system."""

    def test_memory_cache_get_set(self):
        """Test memory cache get/set."""
        cache = MemoryCache()

        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"
        assert cache.get("key2") is None

    def test_memory_cache_expiry(self):
        """Test memory cache expiry."""
        cache = MemoryCache(ttl_seconds=0.1)

        cache.set("key", "value")
        assert cache.get("key") == "value"

        time.sleep(0.2)
        assert cache.get("key") is None

    def test_memory_cache_stats(self):
        """Test memory cache statistics."""
        cache = MemoryCache()

        cache.set("key", "value")
        cache.get("key")  # Hit
        cache.get("key")  # Hit
        cache.get("missing")  # Miss

        stats = cache.get_stats()
        assert stats['hits'] == 2
        assert stats['misses'] == 1

    def test_cache_decorator(self):
        """Test cache decorator."""
        cache = Cache(cache_type="memory")
        call_count = 0

        @with_cache(cache=cache)
        def expensive_func(x):
            nonlocal call_count
            call_count += 1
            return x * 2

        # First call
        result1 = expensive_func(5)
        assert result1 == 10
        assert call_count == 1

        # Second call (cached)
        result2 = expensive_func(5)
        assert result2 == 10
        assert call_count == 1  # Not called again

        # Different argument
        result3 = expensive_func(10)
        assert result3 == 20
        assert call_count == 2


def test_integration_all_features():
    """Integration test using all production features."""
    from llms_council.caching import Cache, with_cache
    from llms_council.metrics import get_tracker
    from llms_council.rate_limiting import RateLimiter
    from llms_council.resilience import with_retries

    # Setup
    tracker = get_tracker()
    cache = Cache(cache_type="memory")
    limiter = RateLimiter(requests_per_minute=100)

    @with_cache(cache=cache)
    @with_retries(max_attempts=2, initial_delay=0.01)
    @track_performance(tracker)
    def integrated_operation(query: str):
        if not limiter.allow_request():
            raise RuntimeError("Rate limit exceeded")

        return f"Result for {query}"

    # Execute
    result = integrated_operation("test")
    assert result == "Result for test"

    # Verify tracking
    report = tracker.get_report()
    assert report.total_executions > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
