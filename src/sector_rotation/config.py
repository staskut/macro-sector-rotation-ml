"""Project configuration loading and validation."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


class ConfigurationError(ValueError):
    """Raised when project settings are missing or inconsistent."""


@dataclass(frozen=True)
class UniverseSettings:
    core: tuple[str, ...]
    recent: tuple[str, ...]
    benchmarks: tuple[str, ...]
    defensive: tuple[str, ...]
    volatility: tuple[str, ...]

    @property
    def all_tickers(self) -> tuple[str, ...]:
        return (
            self.core
            + self.recent
            + self.benchmarks
            + self.defensive
            + self.volatility
        )


@dataclass(frozen=True)
class DataSettings:
    start: str
    end: str | None
    price_file: Path
    fred_file: Path
    factors_file: Path
    dataset_file: Path
    results_dir: Path


@dataclass(frozen=True)
class Settings:
    project_name: str
    project_root: Path
    universe: UniverseSettings
    data: DataSettings


def _ticker_group(raw: dict[str, object], name: str) -> tuple[str, ...]:
    value = raw.get(name, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigurationError(f"universe.{name} must be a list of ticker strings")
    cleaned = tuple(item.strip().upper() for item in value if item.strip())
    if len(cleaned) != len(value):
        raise ConfigurationError(f"universe.{name} contains an empty ticker")
    return cleaned


def load_settings(path: str | Path = "config/project.toml") -> Settings:
    """Load TOML settings and resolve data paths from the repository root."""

    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise ConfigurationError(f"configuration file does not exist: {config_path}")

    with config_path.open("rb") as file:
        raw = tomllib.load(file)

    project_raw = raw.get("project")
    universe_raw = raw.get("universe")
    data_raw = raw.get("data")
    if not isinstance(project_raw, dict):
        raise ConfigurationError("missing [project] section")
    if not isinstance(universe_raw, dict):
        raise ConfigurationError("missing [universe] section")
    if not isinstance(data_raw, dict):
        raise ConfigurationError("missing [data] section")

    project_name = project_raw.get("name")
    if not isinstance(project_name, str) or not project_name.strip():
        raise ConfigurationError("project.name must be a non-empty string")

    universe = UniverseSettings(
        core=_ticker_group(universe_raw, "core"),
        recent=_ticker_group(universe_raw, "recent"),
        benchmarks=_ticker_group(universe_raw, "benchmarks"),
        defensive=_ticker_group(universe_raw, "defensive"),
        volatility=_ticker_group(universe_raw, "volatility"),
    )
    if not universe.core:
        raise ConfigurationError("universe.core must contain at least one sector ETF")

    duplicates = sorted(
        ticker
        for ticker in set(universe.all_tickers)
        if universe.all_tickers.count(ticker) > 1
    )
    if duplicates:
        raise ConfigurationError(
            "tickers must appear in only one universe group: " + ", ".join(duplicates)
        )

    start = data_raw.get("start")
    end = data_raw.get("end", "")
    path_keys = (
        "price_file",
        "fred_file",
        "factors_file",
        "dataset_file",
        "results_dir",
    )
    if not isinstance(start, str) or not start.strip():
        raise ConfigurationError("data.start must be a date string")
    if not isinstance(end, str):
        raise ConfigurationError("data.end must be a date string or empty")
    for key in path_keys:
        value = data_raw.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ConfigurationError(f"data.{key} must be a non-empty path")

    project_root = config_path.parent.parent
    data = DataSettings(
        start=start.strip(),
        end=end.strip() or None,
        price_file=(project_root / str(data_raw["price_file"])).resolve(),
        fred_file=(project_root / str(data_raw["fred_file"])).resolve(),
        factors_file=(project_root / str(data_raw["factors_file"])).resolve(),
        dataset_file=(project_root / str(data_raw["dataset_file"])).resolve(),
        results_dir=(project_root / str(data_raw["results_dir"])).resolve(),
    )
    return Settings(
        project_name=project_name.strip(),
        project_root=project_root,
        universe=universe,
        data=data,
    )
