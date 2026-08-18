"""Performance metrics and tracing for LLMs Council framework."""

import tracemalloc
from dataclasses import dataclass, field
from datetime import datetime
from functools import wraps
from pathlib import Path


@dataclass
class ExecutionMetrics:
    """Metrics for a single execution."""
    function_name: str
    start_time: datetime
    end_time: datetime | None = None
    duration_seconds: float = 0.0
    memory_bytes: int = 0
    peak_memory_bytes: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    status: str = "running"  # running, success, error
    error_message: str | None = None

    def complete(self, status: str = "success", error: str | None = None) -> None:
        """Mark execution as complete."""
        self.end_time = datetime.now()
        self.duration_seconds = (self.end_time - self.start_time).total_seconds()
        self.status = status
        self.error_message = error


@dataclass
class PerformanceReport:
    """Report of all collected metrics."""
    total_executions: int = 0
    successful_executions: int = 0
    failed_executions: int = 0
    total_duration: float = 0.0
    avg_duration: float = 0.0
    min_duration: float = float('inf')
    max_duration: float = 0.0
    total_memory: int = 0
    peak_memory: int = 0
    total_tokens: int = 0
    metrics_by_function: dict[str, list] = field(default_factory=dict)

    def add_metric(self, metric: ExecutionMetrics) -> None:
        """Add execution metric to report."""
        self.total_executions += 1

        if metric.status == "success":
            self.successful_executions += 1
        else:
            self.failed_executions += 1

        if metric.duration_seconds >= 0:
            self.total_duration += metric.duration_seconds
            self.min_duration = min(self.min_duration, metric.duration_seconds)
            self.max_duration = max(self.max_duration, metric.duration_seconds)

        self.total_memory += metric.memory_bytes
        self.peak_memory = max(self.peak_memory, metric.peak_memory_bytes)
        self.total_tokens += metric.input_tokens + metric.output_tokens

        if metric.function_name not in self.metrics_by_function:
            self.metrics_by_function[metric.function_name] = []
        self.metrics_by_function[metric.function_name].append(metric)

        # Recalculate averages
        if self.successful_executions > 0:
            self.avg_duration = self.total_duration / self.successful_executions

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'total_executions': self.total_executions,
            'successful_executions': self.successful_executions,
            'failed_executions': self.failed_executions,
            'total_duration_seconds': round(self.total_duration, 3),
            'avg_duration_seconds': round(self.avg_duration, 3),
            'min_duration_seconds': round(self.min_duration, 3) if self.min_duration != float('inf') else 0,
            'max_duration_seconds': round(self.max_duration, 3),
            'total_memory_mb': round(self.total_memory / (1024 * 1024), 2),
            'peak_memory_mb': round(self.peak_memory / (1024 * 1024), 2),
            'total_tokens': self.total_tokens,
            'by_function': {
                func: len(metrics)
                for func, metrics in self.metrics_by_function.items()
            }
        }


class PerformanceTracker:
    """Track performance metrics across execution."""

    def __init__(self):
        self.report = PerformanceReport()
        self._current_metric: ExecutionMetrics | None = None
        self._tracking_enabled = True

    def start_tracking(self, function_name: str) -> ExecutionMetrics:
        """Start tracking a function execution."""
        if not self._tracking_enabled:
            return ExecutionMetrics(function_name, datetime.now())

        # Start memory tracking
        tracemalloc.start()

        metric = ExecutionMetrics(
            function_name=function_name,
            start_time=datetime.now()
        )
        self._current_metric = metric
        return metric

    def end_tracking(self, metric: ExecutionMetrics,
                     status: str = "success",
                     error: str | None = None) -> None:
        """End tracking and record metric."""
        if not self._tracking_enabled:
            return

        # Get memory usage
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        metric.memory_bytes = current
        metric.peak_memory_bytes = peak
        metric.complete(status, error)

        self.report.add_metric(metric)
        self._current_metric = None

    def set_token_counts(self, metric: ExecutionMetrics,
                        input_tokens: int = 0,
                        output_tokens: int = 0) -> None:
        """Set token counts for a metric."""
        metric.input_tokens = input_tokens
        metric.output_tokens = output_tokens

    def get_report(self) -> PerformanceReport:
        """Get current performance report."""
        return self.report

    def reset(self) -> None:
        """Reset all metrics."""
        self.report = PerformanceReport()
        self._current_metric = None

    def enable(self) -> None:
        """Enable tracking."""
        self._tracking_enabled = True

    def disable(self) -> None:
        """Disable tracking."""
        self._tracking_enabled = False


def track_performance(tracker: PerformanceTracker):
    """Decorator to track function performance."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not tracker._tracking_enabled:
                return func(*args, **kwargs)

            metric = tracker.start_tracking(f"{func.__module__}.{func.__name__}")

            try:
                result = func(*args, **kwargs)
                tracker.end_tracking(metric, "success")
                return result
            except Exception as e:
                tracker.end_tracking(metric, "error", str(e))
                raise

        return wrapper
    return decorator


# Global tracker instance
_global_tracker: PerformanceTracker | None = None


def get_tracker() -> PerformanceTracker:
    """Get global performance tracker."""
    global _global_tracker
    if _global_tracker is None:
        _global_tracker = PerformanceTracker()
    return _global_tracker


def save_metrics_report(filepath: str) -> None:
    """Save performance report to file."""
    import json
    tracker = get_tracker()
    report = tracker.get_report()

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w') as f:
        json.dump(report.to_dict(), f, indent=2)
