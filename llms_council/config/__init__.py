"""Configuration management for LLMs Council framework.

Supports YAML/JSON configuration files with environment variable overrides.
"""

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PromptConfig:
    """Configuration for agent prompts."""
    generator: str = "Generate a comprehensive response to:"
    fact_auditor: str = "Audit the factual claims in:"
    adversary: str = "Challenge the reasoning in:"
    uncertainty_estimator: str = "Estimate uncertainty in:"
    judge: str = "Evaluate and judge:"


@dataclass
class VerificationConfig:
    """Configuration for verification layer."""
    decomposer_prompt: str = "Extract atomic claims from:"
    verifier_prompt: str = "Verify if this claim is supported by:"
    adversary_prompt: str = "Identify vulnerabilities in:"
    evidence_corpus_size: int = 5
    min_credibility_score: float = 0.5
    support_threshold: float = 0.6


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    enabled: bool = True
    level: str = "INFO"  # DEBUG, INFO, WARNING, ERROR, CRITICAL
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str | None = None  # Log to file if specified
    console: bool = True  # Also log to console


@dataclass
class PerformanceConfig:
    """Configuration for performance metrics."""
    enabled: bool = True
    track_latency: bool = True
    track_memory: bool = True
    track_tokens: bool = True


@dataclass
class RateLimitConfig:
    """Configuration for rate limiting."""
    enabled: bool = False
    requests_per_minute: int = 60
    burst_size: int = 10


@dataclass
class CacheConfig:
    """Configuration for caching."""
    enabled: bool = True
    type: str = "memory"  # memory or redis (future)
    ttl_seconds: int = 3600
    max_size: int = 1000


@dataclass
class LLMConfig:
    """Configuration for LLM settings."""
    model: str = "mock"  # mock, gpt-4, claude-3, etc.
    temperature: float = 0.7
    max_tokens: int = 2000
    timeout_seconds: int = 30
    retry_attempts: int = 3
    retry_delay_seconds: float = 1.0


@dataclass
class FrameworkConfig:
    """Complete framework configuration."""
    prompts: PromptConfig = field(default_factory=PromptConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    @classmethod
    def from_file(cls, filepath: str) -> "FrameworkConfig":
        """Load configuration from YAML or JSON file."""
        path = Path(filepath)

        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {filepath}")

        with open(path) as f:
            if filepath.endswith('.json'):
                data = json.load(f)
            elif filepath.endswith('.yaml') or filepath.endswith('.yml'):
                try:
                    import yaml
                    data = yaml.safe_load(f)
                except ImportError as exc:
                    raise ImportError(
                        "PyYAML required for .yaml files. Install with: pip install pyyaml"
                    ) from exc
            else:
                raise ValueError(f"Unsupported file format: {filepath}")

        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FrameworkConfig":
        """Load configuration from dictionary."""
        config_dict = {}

        # Build nested dataclass objects
        if 'prompts' in data:
            config_dict['prompts'] = PromptConfig(**data['prompts'])
        if 'verification' in data:
            config_dict['verification'] = VerificationConfig(**data['verification'])
        if 'logging' in data:
            config_dict['logging'] = LoggingConfig(**data['logging'])
        if 'performance' in data:
            config_dict['performance'] = PerformanceConfig(**data['performance'])
        if 'rate_limit' in data:
            config_dict['rate_limit'] = RateLimitConfig(**data['rate_limit'])
        if 'cache' in data:
            config_dict['cache'] = CacheConfig(**data['cache'])
        if 'llm' in data:
            config_dict['llm'] = LLMConfig(**data['llm'])

        return cls(**config_dict)

    @classmethod
    def from_env(cls) -> "FrameworkConfig":
        """Load configuration from environment variables.

        Expected format: LLMS_CONFIG_SECTION_KEY=value
        Example: LLMS_CONFIG_LLM_MODEL=gpt-4
        """
        config = cls()

        # Override from environment variables
        for key, value in os.environ.items():
            if not key.startswith('LLMS_CONFIG_'):
                continue

            parts = key[12:].lower().split('_')  # Remove LLMS_CONFIG_ prefix

            if len(parts) < 2:
                continue

            section = parts[0]
            field_name = '_'.join(parts[1:])

            # Map section names to config objects
            section_map = {
                'prompts': config.prompts,
                'verification': config.verification,
                'logging': config.logging,
                'performance': config.performance,
                'rate_limit': config.rate_limit,
                'cache': config.cache,
                'llm': config.llm,
            }

            if section in section_map:
                obj = section_map[section]
                if hasattr(obj, field_name):
                    setattr(obj, field_name, value)

        return config

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'prompts': asdict(self.prompts),
            'verification': asdict(self.verification),
            'logging': asdict(self.logging),
            'performance': asdict(self.performance),
            'rate_limit': asdict(self.rate_limit),
            'cache': asdict(self.cache),
            'llm': asdict(self.llm),
        }

    def to_json(self) -> str:
        """Convert configuration to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def save(self, filepath: str) -> None:
        """Save configuration to file (JSON or YAML)."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        if filepath.endswith('.json'):
            with open(path, 'w') as f:
                f.write(self.to_json())
        elif filepath.endswith('.yaml') or filepath.endswith('.yml'):
            try:
                import yaml
                with open(path, 'w') as f:
                    yaml.dump(self.to_dict(), f, default_flow_style=False)
            except ImportError as exc:
                raise ImportError(
                    "PyYAML required for .yaml files. Install with: pip install pyyaml"
                ) from exc
        else:
            raise ValueError(f"Unsupported file format: {filepath}")


# Global configuration instance
_global_config: FrameworkConfig | None = None


def get_config() -> FrameworkConfig:
    """Get the global configuration instance."""
    global _global_config
    if _global_config is None:
        _global_config = FrameworkConfig()
    return _global_config


def set_config(config: FrameworkConfig) -> None:
    """Set the global configuration instance."""
    global _global_config
    _global_config = config


def load_config(filepath: str) -> FrameworkConfig:
    """Load configuration from file and set as global."""
    config = FrameworkConfig.from_file(filepath)
    set_config(config)
    return config


def load_config_from_env() -> FrameworkConfig:
    """Load configuration from environment variables and set as global."""
    config = FrameworkConfig.from_env()
    set_config(config)
    return config


__all__ = [
    'FrameworkConfig',
    'PromptConfig',
    'VerificationConfig',
    'LoggingConfig',
    'PerformanceConfig',
    'RateLimitConfig',
    'CacheConfig',
    'LLMConfig',
    'get_config',
    'set_config',
    'load_config',
    'load_config_from_env',
]
