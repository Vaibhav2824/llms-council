"""
Production Readiness Example - Phase 2 of LLMs Council Framework

Demonstrates:
- Configuration management (YAML/JSON)
- Logging and tracing
- Performance metrics
- Error handling and retries
- Rate limiting
- Caching
"""

from pathlib import Path

from llms_council.caching import Cache, with_cache
from llms_council.config import FrameworkConfig
from llms_council.logging_module import configure_logging, get_logger
from llms_council.metrics import get_tracker, track_performance
from llms_council.rate_limiting import RateLimiter
from llms_council.resilience import with_circuit_breaker, with_retries


def example_1_configuration():
    """Example 1: Configuration Management"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Configuration Management")
    print("="*70)

    # Create default config
    config = FrameworkConfig()
    print("\n[+] Created default config")
    print(f"  - LLM Model: {config.llm.model}")
    print(f"  - Cache Enabled: {config.cache.enabled}")
    print(f"  - Logging Level: {config.logging.level}")

    # Modify configuration
    config.llm.model = "gpt-4"
    config.llm.temperature = 0.5
    config.cache.ttl_seconds = 1800
    print("\n[+] Modified config")
    print(f"  - LLM Model: {config.llm.model}")
    print(f"  - Temperature: {config.llm.temperature}")
    print(f"  - Cache TTL: {config.cache.ttl_seconds}s")

    # Save to file
    config_path = Path("config_example.json")
    config.save(str(config_path))
    print(f"\n[+] Saved to {config_path}")

    # Load from file
    loaded_config = FrameworkConfig.from_file(str(config_path))
    print("[+] Loaded from file")
    print(f"  - Model: {loaded_config.llm.model}")
    print(f"  - TTL: {loaded_config.cache.ttl_seconds}s")

    # Clean up
    config_path.unlink()
    return config


def example_2_logging_and_tracing(config):
    """Example 2: Logging and Tracing"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Logging and Tracing")
    print("="*70)

    # Configure logging
    logger = configure_logging(
        enabled=True,
        level="DEBUG",
        console=True,
        file=None
    )
    print("\n[+] Configured logging (DEBUG level, console output)")

    # Use context-aware logging
    logger.push_context("main_workflow")
    logger.info("Starting main workflow")

    logger.push_context("initialization")
    logger.debug("Initializing components")
    logger.info("Initialization complete")
    logger.pop_context()

    logger.push_context("processing")
    logger.info("Processing queries")
    logger.pop_context()

    logger.pop_context()
    print("[+] Demonstrated context-aware logging with stack")


def example_3_performance_metrics():
    """Example 3: Performance Metrics"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Performance Metrics")
    print("="*70)

    tracker = get_tracker()

    @track_performance(tracker)
    def slow_operation(duration: float):
        """Simulated operation."""
        import time
        time.sleep(duration)
        return f"Completed after {duration}s"

    # Execute tracked operations
    print("\n[+] Tracking performance of operations...")
    for i in range(3):
        result = slow_operation(0.1)
        print(f"  Run {i+1}: {result}")

    # Get report
    report = tracker.get_report()
    print("\n[+] Performance Report:")
    print(f"  - Total Executions: {report.total_executions}")
    print(f"  - Successful: {report.successful_executions}")
    print(f"  - Total Duration: {report.total_duration:.3f}s")
    print(f"  - Average Duration: {report.avg_duration:.3f}s")
    print(f"  - Min/Max Duration: {report.min_duration:.3f}s / {report.max_duration:.3f}s")


def example_4_error_handling_and_retries():
    """Example 4: Error Handling and Retries"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Error Handling and Retries")
    print("="*70)

    from llms_council.resilience import RetryableError

    attempt_count = 0

    @with_retries(
        max_attempts=3,
        initial_delay=0.1,
        exponential_base=2.0,
        retryable_exceptions=(RetryableError,)
    )
    def unstable_operation():
        """Simulated operation that fails then succeeds."""
        nonlocal attempt_count
        attempt_count += 1

        if attempt_count < 3:
            raise RetryableError(f"Temporary failure on attempt {attempt_count}")

        return "Success!"

    print("\n[+] Testing retry logic...")
    result = unstable_operation()
    print(f"  - Result: {result}")
    print(f"  - Attempts: {attempt_count}")

    # Circuit breaker example

    failure_count = 0

    @with_circuit_breaker(
        failure_threshold=2,
        recovery_timeout=0.5,
        expected_exceptions=(ValueError,)
    )
    def protected_operation(fail: bool = False):
        """Operation protected by circuit breaker."""
        nonlocal failure_count

        if fail:
            failure_count += 1
            raise ValueError("Simulated failure")

        return "Operation successful"

    print("\n[+] Testing circuit breaker...")
    try:
        protected_operation(fail=True)
    except ValueError as e:
        print(f"  - Failure 1: {e}")

    try:
        protected_operation(fail=True)
    except ValueError as e:
        print(f"  - Failure 2: {e}")

    try:
        protected_operation(fail=True)
    except RuntimeError as e:
        print(f"  - Circuit Open: {e}")


def example_5_rate_limiting():
    """Example 5: Rate Limiting"""
    print("\n" + "="*70)
    print("EXAMPLE 5: Rate Limiting")
    print("="*70)

    # Create rate limiter
    limiter = RateLimiter(
        algorithm="token_bucket",
        requests_per_minute=10,  # 10 req/min = ~0.17 req/sec
        burst_size=3
    )

    print("\n[+] Created rate limiter (10 req/min, burst 3)")

    # Simulate requests
    print("[+] Testing requests...")
    allowed = 0
    denied = 0

    for i in range(5):
        if limiter.allow_request():
            allowed += 1
            print(f"  - Request {i+1}: ALLOWED")
        else:
            denied += 1
            print(f"  - Request {i+1}: DENIED")

    stats = limiter.get_stats()
    print("\n[+] Rate Limit Stats:")
    print(f"  - Allowed: {stats.requests_allowed}")
    print(f"  - Denied: {stats.requests_denied}")
    print(f"  - Rate: {stats.current_rate:.2f} req/sec")


def example_6_caching():
    """Example 6: Caching"""
    print("\n" + "="*70)
    print("EXAMPLE 6: Caching")
    print("="*70)

    # Create cache
    cache = Cache(cache_type="memory", max_size=100, ttl_seconds=3600)
    print("\n[+] Created in-memory cache")

    # Cached function
    @with_cache(cache=cache)
    def expensive_operation(query: str):
        """Simulated expensive operation."""
        import time
        time.sleep(0.1)  # Simulate work
        return f"Result for: {query}"

    print("[+] Executing operations with caching...")

    # First call - cache miss
    result1 = expensive_operation("What is AI?")
    print(f"  - Call 1 (cold): {result1}")

    # Second call - cache hit
    result2 = expensive_operation("What is AI?")
    print(f"  - Call 2 (warm): {result2}")

    # Different query - cache miss
    result3 = expensive_operation("What is ML?")
    print(f"  - Call 3 (cold): {result3}")

    # Stats
    stats = cache.get_stats()
    print("\n[+] Cache Stats:")
    print(f"  - Size: {stats['size']}")
    print(f"  - Hits: {stats['hits']}")
    print(f"  - Misses: {stats['misses']}")
    print(f"  - Hit Rate: {stats['hit_rate']:.1%}")


def example_7_integrated_workflow():
    """Example 7: Integrated Production Workflow"""
    print("\n" + "="*70)
    print("EXAMPLE 7: Integrated Production Workflow")
    print("="*70)

    # Setup
    logger = get_logger("workflow")
    tracker = get_tracker()
    cache = Cache(cache_type="memory", ttl_seconds=3600)
    limiter = RateLimiter(requests_per_minute=60, algorithm="token_bucket")

    print("\n[+] Initialized all production components")

    # Define integrated operation
    @with_cache(cache=cache)
    @with_retries(max_attempts=2, initial_delay=0.1)
    @track_performance(tracker)
    def production_operation(query: str):
        """Production operation with all safeguards."""
        if not limiter.allow_request():
            raise RuntimeError("Rate limit exceeded")

        logger.info(f"Processing query: {query}")

        # Simulate work
        import time
        time.sleep(0.05)

        result = f"Answer to '{query}'"
        logger.info(f"Generated result: {result}")

        return result

    # Execute operations
    print("[+] Executing production workflow...")

    for i in range(3):
        try:
            query = f"Query {i+1}"
            result = production_operation(query)
            print(f"  - {query}: SUCCESS -> {result}")
        except Exception as e:
            print(f"  - {query}: ERROR -> {e}")

    # Report
    print("\n[+] Integrated Workflow Report:")
    cache_stats = cache.get_stats()
    rate_stats = limiter.get_stats()
    perf_report = tracker.get_report()

    print(f"  - Cache Hits: {cache_stats['hits']}")
    print(f"  - Rate Limit Allows: {rate_stats.requests_allowed}")
    print(f"  - Operations Tracked: {perf_report.total_executions}")


def main():
    """Run all examples."""
    print("\n")
    print("=" * 70)
    print("PHASE 2: Production Readiness Examples")
    print("Configuration, Logging, Metrics, Error Handling, Caching")
    print("=" * 70)

    # Run examples
    config = example_1_configuration()
    example_2_logging_and_tracing(config)
    example_3_performance_metrics()
    example_4_error_handling_and_retries()
    example_5_rate_limiting()
    example_6_caching()
    example_7_integrated_workflow()

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("""
[+] Configuration Management
  - Load/save YAML and JSON configs
  - Environment variable overrides
  - Programmatic configuration

[+] Logging & Tracing
  - Contextual logging with stack
  - Console and file output
  - Configurable log levels

[+] Performance Metrics
  - Track latency, memory, tokens
  - Per-function statistics
  - Hit/miss rates

[+] Error Handling & Retries
  - Configurable retry logic
  - Exponential backoff
  - Circuit breaker pattern

[+] Rate Limiting
  - Token bucket algorithm
  - Sliding window algorithm
  - Statistics tracking

[+] Caching
  - In-memory and file-based
  - TTL support
  - LRU eviction
  - Decorator support

[+] Integrated Workflow
  - All components work together
  - Composable patterns
  - Production-grade reliability
    """)

    print("="*70)
    print("[COMPLETE] All production readiness features demonstrated!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
