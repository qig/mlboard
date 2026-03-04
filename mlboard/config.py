"""YAML configuration loading for mlboard simulations."""


def load_config(path):
    """Load a YAML config file and return as dict.

    Args:
        path: Path to a YAML file.

    Returns:
        dict of configuration values.

    Raises:
        ImportError: If PyYAML is not installed (install mlboard[config]).
    """
    try:
        import yaml
    except ImportError:
        raise ImportError(
            "PyYAML is required for config loading. "
            "Install with: pip install mlboard[config]"
        )

    with open(path, "r") as f:
        data = yaml.safe_load(f)

    return data if data is not None else {}


def merge_config(config_file=None, **kwargs):
    """Load YAML config (if given) and overlay keyword arguments.

    kwargs take precedence over YAML values.

    Args:
        config_file: Optional path to a YAML config file.
        **kwargs: Override values (take precedence over YAML).

    Returns:
        Merged dict of configuration values.
    """
    base = load_config(config_file) if config_file else {}
    base.update({k: v for k, v in kwargs.items() if v is not None})
    return base
