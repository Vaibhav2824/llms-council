"""Caching layer for LLMs Council framework."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar('T')


@dataclass
class CacheEntry:
    """A single cache entry."""
    key: str
    value: Any
    created_at: datetime
    expires_at: datetime | None
    hit_count: int = 0

    def is_expired(self) -> bool:
        """Check if entry has expired."""
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at


class MemoryCache:
    """In-memory cache with TTL support."""

    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        """Initialize memory cache.

        Args:
            max_size: Maximum number of entries
            ttl_seconds: Time-to-live in seconds (0 = no expiry)
        """
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache = {}
        self.hits = 0
        self.misses = 0

    def _make_key(self, key: str) -> str:
        """Normalize cache key."""
        return hashlib.sha256(key.encode()).hexdigest()

    def get(self, key: str) -> Any | None:
        """Get value from cache."""
        cache_key = self._make_key(key)

        if cache_key not in self.cache:
            self.misses += 1
            return None

        entry = self.cache[cache_key]

        if entry.is_expired():
            del self.cache[cache_key]
            self.misses += 1
            return None

        entry.hit_count += 1
        self.hits += 1
        return entry.value

    def set(self, key: str, value: Any) -> None:
        """Set value in cache."""
        # Simple LRU eviction if at capacity
        if len(self.cache) >= self.max_size:
            # Remove least recently used (lowest hit count)
            lru_key = min(
                self.cache.keys(),
                key=lambda k: self.cache[k].hit_count
            )
            del self.cache[lru_key]

        cache_key = self._make_key(key)

        expires_at = None
        if self.ttl_seconds > 0:
            expires_at = datetime.now() + timedelta(seconds=self.ttl_seconds)

        self.cache[cache_key] = CacheEntry(
            key=key,
            value=value,
            created_at=datetime.now(),
            expires_at=expires_at
        )

    def delete(self, key: str) -> None:
        """Delete entry from cache."""
        cache_key = self._make_key(key)
        if cache_key in self.cache:
            del self.cache[cache_key]

    def clear(self) -> None:
        """Clear all cache entries."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0

    def get_stats(self) -> dict:
        """Get cache statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0

        return {
            'size': len(self.cache),
            'max_size': self.max_size,
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'ttl_seconds': self.ttl_seconds,
        }


class FileCache:
    """File-based cache for persistence."""

    def __init__(self, cache_dir: str = ".llms_cache", ttl_seconds: int = 3600):
        """Initialize file cache.

        Args:
            cache_dir: Directory for cache files
            ttl_seconds: Time-to-live in seconds
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self.hits = 0
        self.misses = 0

    def _make_filename(self, key: str) -> str:
        """Generate cache filename from key."""
        hash_key = hashlib.sha256(key.encode()).hexdigest()
        return f"{hash_key}.json"

    def get(self, key: str) -> Any | None:
        """Get value from cache."""
        filepath = self.cache_dir / self._make_filename(key)

        if not filepath.exists():
            self.misses += 1
            return None

        try:
            with open(filepath) as f:
                data = json.load(f)

            # Check expiry
            created_at = datetime.fromisoformat(data['created_at'])
            if self.ttl_seconds > 0:
                if datetime.now() - created_at > timedelta(seconds=self.ttl_seconds):
                    filepath.unlink()
                    self.misses += 1
                    return None

            self.hits += 1
            return data['value']
        except (OSError, json.JSONDecodeError):
            self.misses += 1
            return None

    def set(self, key: str, value: Any) -> None:
        """Set value in cache."""
        filepath = self.cache_dir / self._make_filename(key)

        try:
            data = {
                'key': key,
                'value': value,
                'created_at': datetime.now().isoformat(),
            }

            with open(filepath, 'w') as f:
                json.dump(data, f)
        except (OSError, TypeError):
            # If value is not JSON serializable, skip caching
            pass

    def delete(self, key: str) -> None:
        """Delete entry from cache."""
        filepath = self.cache_dir / self._make_filename(key)
        if filepath.exists():
            filepath.unlink()

    def clear(self) -> None:
        """Clear all cache entries."""
        for filepath in self.cache_dir.glob("*.json"):
            filepath.unlink()
        self.hits = 0
        self.misses = 0

    def get_stats(self) -> dict:
        """Get cache statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0

        return {
            'size': len(list(self.cache_dir.glob("*.json"))),
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'ttl_seconds': self.ttl_seconds,
            'cache_dir': str(self.cache_dir),
        }


class Cache:
    """Unified cache interface."""

    def __init__(self, cache_type: str = "memory", max_size: int = 1000, ttl_seconds: int = 3600):
        """Initialize cache.

        Args:
            cache_type: "memory" or "file"
            max_size: Max size (for memory cache)
            ttl_seconds: Time-to-live
        """
        if cache_type == "memory":
            self.backend = MemoryCache(max_size, ttl_seconds)
        elif cache_type == "file":
            self.backend = FileCache(ttl_seconds=ttl_seconds)
        else:
            raise ValueError(f"Unknown cache type: {cache_type}")

    def get(self, key: str) -> Any | None:
        """Get from cache."""
        return self.backend.get(key)

    def set(self, key: str, value: Any) -> None:
        """Set in cache."""
        self.backend.set(key, value)

    def delete(self, key: str) -> None:
        """Delete from cache."""
        self.backend.delete(key)

    def clear(self) -> None:
        """Clear cache."""
        self.backend.clear()

    def get_stats(self) -> dict:
        """Get statistics."""
        return self.backend.get_stats()


def with_cache(
    cache: Cache | None = None,
    ttl_seconds: int = 3600,
    key_func: Callable | None = None,
):
    """Decorator to add caching to functions.

    Args:
        cache: Cache instance (creates memory cache if None)
        ttl_seconds: Time-to-live
        key_func: Custom function to generate cache key from args/kwargs
    """
    _cache = cache or Cache(cache_type="memory", ttl_seconds=ttl_seconds)

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Generate cache key
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                # Default: use function name + args + kwargs
                cache_key = f"{func.__name__}:{str(args)}:{str(kwargs)}"

            # Try to get from cache
            cached_value = _cache.get(cache_key)
            if cached_value is not None:
                return cached_value

            # Compute and cache
            result = func(*args, **kwargs)
            _cache.set(cache_key, result)

            return result

        # Attach cache for external access
        wrapper.cache = _cache

        return wrapper
    return decorator
