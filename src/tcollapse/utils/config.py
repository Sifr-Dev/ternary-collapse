# TOML config loading (stdlib tomllib) and small helpers.
import tomllib
from pathlib import Path


def load_toml(path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def repo_root() -> Path:
    # src/tcollapse/utils/config.py -> repo root is parents[3]
    return Path(__file__).resolve().parents[3]


def dataset_config_path(name: str) -> Path:
    return repo_root() / "configs" / "datasets" / f"{name}.toml"
