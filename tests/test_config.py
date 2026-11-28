import tempfile
import unittest
from pathlib import Path

from sector_rotation.config import ConfigurationError, load_settings

CONFIG_TEMPLATE = """
[project]
name = "test-project"

[universe]
core = ["XLK", "XLF"]
recent = []
benchmarks = ["SPY"]
defensive = []
volatility = []

[data]
start = "2020-01-01"
end = ""
price_file = "data/raw/prices.parquet"
fred_file = "data/raw/fred.parquet"
factors_file = "data/raw/factors.parquet"
dataset_file = "data/processed/model.parquet"
results_dir = "reports"
"""


class ConfigTests(unittest.TestCase):
    def test_loads_and_resolves_project_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_dir = root / "config"
            config_dir.mkdir()
            path = config_dir / "project.toml"
            path.write_text(CONFIG_TEMPLATE)

            settings = load_settings(path)

            self.assertEqual(settings.project_name, "test-project")
            self.assertEqual(settings.universe.all_tickers, ("XLK", "XLF", "SPY"))
            self.assertIsNone(settings.data.end)
            self.assertEqual(
                settings.data.price_file,
                (root / "data" / "raw" / "prices.parquet").resolve(),
            )

    def test_rejects_duplicate_ticker_groups(self) -> None:
        duplicate_config = CONFIG_TEMPLATE.replace(
            'benchmarks = ["SPY"]', 'benchmarks = ["XLK"]'
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_dir = root / "config"
            config_dir.mkdir()
            path = config_dir / "project.toml"
            path.write_text(duplicate_config)

            with self.assertRaisesRegex(ConfigurationError, "only one universe group"):
                load_settings(path)


if __name__ == "__main__":
    unittest.main()
