"""Strict, versioned configuration for future APOGEE experiments."""

from .schema import (
    Config,
    ConfigError,
    default_config,
    load_config,
    resolve_config,
    save_config,
)

__all__ = [
    "Config",
    "ConfigError",
    "default_config",
    "load_config",
    "resolve_config",
    "save_config",
]
