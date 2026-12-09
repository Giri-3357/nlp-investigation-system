"""Load the YAML configuration and resolve paths.

Relative paths in the config are resolved against the project root, defined as the
folder above the config file's folder (configs/default.yaml -> project root). This
lets tests use a temporary project with its own config.
"""
from pathlib import Path

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "configs" / "default.yaml"


def load_config(path=None):
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = path.resolve().parent.parent
    cfg["root"] = root
    for key, value in cfg.get("paths", {}).items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else root / p
    return cfg


def relative_to_root(cfg, path):
    """Store paths in the manifest relative to the project root, so the repo is portable."""
    try:
        return Path(path).resolve().relative_to(cfg["root"]).as_posix()
    except ValueError:
        return Path(path).as_posix()


def absolute_from_root(cfg, path):
    p = Path(path)
    return p if p.is_absolute() else cfg["root"] / p
