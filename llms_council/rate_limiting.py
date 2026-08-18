"""Rate limiting for LLMs Council framework."""

import time
from collections import deque
from dataclasses import dataclass
from threading import Lock


@dataclass
class RateLimitStats:
    """Statistics for rate limiting."""
    requests_allowed: int = 0
    requests_denied: int = 0
    current_rate: float = 0.0
    reset_time: float | None = None


class TokenBucketLimiter:
    """Token bucket algorithm for rate limiting."""

    def __init__(self,
                 requests_per_minute: int = 60,
                 burst_size: int = 10):
        """Initialize rate limiter.

        Args:
            requests_per_minute: Sustained rate limit
            burst_size: Maximum burst size
        """
        self.rate_per_second = requests_per_minute / 60.0
        self.burst_size = burst_size

        self.tokens = float(burst_size)
        self.last_update = time.time()
        self.lock = Lock()

        self.stats = RateLimitStats()

    def allow_request(self) -> bool:
        """Check if request is allowed."""
        with self.lock:
            self._refill_tokens()

            if self.tokens >= 1.0:
                self.tokens -= 1.0
                self.stats.requests_allowed += 1
                return True
            else:
                self.stats.requests_denied += 1
                return False

    def _refill_tokens(self) -> None:
        """Refill tokens based on elapsed time."""
        now = time.time()
        elapsed = now - self.last_update

        self.tokens = min(
            self.burst_size,
            self.tokens + elapsed * self.rate_per_second
        )
        self.last_update = now

        # Update current rate
        if elapsed > 0:
            self.stats.current_rate = self.rate_per_second

    def wait_if_needed(self) -> float:
        """Wait if rate limit is hit. Returns wait time."""
        with self.lock:
            self._refill_tokens()

            if self.tokens < 1.0:
                wait_time = (1.0 - self.tokens) / self.rate_per_second
                self.last_update += wait_time
                self.tokens = 1.0
                return wait_time

        return 0.0

    def get_stats(self) -> RateLimitStats:
        """Get rate limiting statistics."""
        return self.stats

    def reset(self) -> None:
        """Reset rate limiter."""
        with self.lock:
            self.tokens = float(self.burst_size)
            self.last_update = time.time()


class SlidingWindowLimiter:
    """Sliding window algorithm for rate limiting."""

    def __init__(self, requests_per_minute: int = 60):
        """Initialize rate limiter.

        Args:
            requests_per_minute: Rate limit
        """
        self.requests_per_minute = requests_per_minute
        self.window_size = 60.0  # 1 minute window

        self.requests = deque()
        self.lock = Lock()
        self.stats = RateLimitStats()

    def allow_request(self) -> bool:
        """Check if request is allowed."""
        with self.lock:
            now = time.time()

            # Remove old requests outside window
            while self.requests and self.requests[0] < now - self.window_size:
                self.requests.popleft()

            if len(self.requests) < self.requests_per_minute:
                self.requests.append(now)
                self.stats.requests_allowed += 1
                return True
            else:
                self.stats.requests_denied += 1
                return False

    def get_stats(self) -> RateLimitStats:
        """Get rate limiting statistics."""
        return self.stats

    def reset(self) -> None:
        """Reset rate limiter."""
        with self.lock:
            self.requests.clear()


class RateLimiter:
    """Rate limiter with configurable algorithm."""

    def __init__(self,
                 algorithm: str = "token_bucket",
                 requests_per_minute: int = 60,
                 burst_size: int = 10):
        """Initialize rate limiter.

        Args:
            algorithm: "token_bucket" or "sliding_window"
            requests_per_minute: Rate limit
            burst_size: Maximum burst (for token bucket)
        """
        if algorithm == "token_bucket":
            self.limiter = TokenBucketLimiter(requests_per_minute, burst_size)
        elif algorithm == "sliding_window":
            self.limiter = SlidingWindowLimiter(requests_per_minute)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

    def allow_request(self) -> bool:
        """Check if request is allowed."""
        return self.limiter.allow_request()

    def wait_if_needed(self) -> float:
        """Wait if rate limit is hit."""
        if hasattr(self.limiter, 'wait_if_needed'):
            return self.limiter.wait_if_needed()

        # For sliding window, calculate wait time
        while not self.limiter.allow_request():
            time.sleep(0.01)

        return 0.0

    def get_stats(self) -> RateLimitStats:
        """Get statistics."""
        return self.limiter.get_stats()

    def reset(self) -> None:
        """Reset limiter."""
        self.limiter.reset()


def with_rate_limit(
    requests_per_minute: int = 60,
    algorithm: str = "token_bucket",
    wait_if_limited: bool = False
):
    """Decorator to add rate limiting to functions.

    Args:
        requests_per_minute: Rate limit
        algorithm: "token_bucket" or "sliding_window"
        wait_if_limited: If True, wait for rate limit to reset; if False, raise error
    """
    limiter = RateLimiter(algorithm, requests_per_minute)

    def decorator(func):
        def wrapper(*args, **kwargs):
            if wait_if_limited:
                limiter.wait_if_needed()
                return func(*args, **kwargs)
            else:
                if limiter.allow_request():
                    return func(*args, **kwargs)
                else:
                    raise RateLimitError(
                        f"Rate limit exceeded ({requests_per_minute} req/min)"
                    )

        return wrapper
    return decorator


class RateLimitError(Exception):
    """Raised when rate limit is exceeded."""
    pass
