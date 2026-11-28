"""Kenneth French monthly factor downloads and parsing."""

from __future__ import annotations

from io import BytesIO, StringIO
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd

FIVE_FACTOR_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_5_Factors_2x3_CSV.zip"
)
MOMENTUM_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Momentum_Factor_CSV.zip"
)


class FrenchDataError(ValueError):
    """Raised when a factor archive cannot be parsed."""


def _download_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "macro-sector-rotation-ml/0.1"})
    with urlopen(request, timeout=60) as response:
        return response.read()


def _csv_from_zip(content: bytes) -> str:
    with ZipFile(BytesIO(content)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not names:
            raise FrenchDataError("factor archive contains no CSV file")
        return archive.read(names[0]).decode("utf-8", errors="replace")


def parse_monthly_factor_csv(text: str) -> pd.DataFrame:
    """Extract the monthly section from a Kenneth French CSV file."""

    lines = text.splitlines()
    header_index = next(
        (index for index, line in enumerate(lines) if line.lstrip().startswith(",")),
        None,
    )
    if header_index is None:
        raise FrenchDataError("could not find the monthly factor header")

    rows = [lines[header_index]]
    for line in lines[header_index + 1 :]:
        first = line.split(",", maxsplit=1)[0].strip()
        if len(first) != 6 or not first.isdigit():
            break
        rows.append(line)
    if len(rows) == 1:
        raise FrenchDataError("could not find monthly factor rows")

    frame = pd.read_csv(StringIO("\n".join(rows)))
    frame = frame.rename(columns={frame.columns[0]: "month"})
    frame["month"] = pd.PeriodIndex(frame["month"].astype(str), freq="M")
    for column in frame.columns[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce") / 100.0
    frame.columns = [
        str(column).strip().lower().replace("-", "_").replace(" ", "_")
        for column in frame.columns
    ]
    return frame


def download_french_factors() -> pd.DataFrame:
    """Download and join the five-factor and momentum monthly tables."""

    five = parse_monthly_factor_csv(_csv_from_zip(_download_bytes(FIVE_FACTOR_URL)))
    momentum = parse_monthly_factor_csv(_csv_from_zip(_download_bytes(MOMENTUM_URL)))
    momentum_column = next(
        (column for column in momentum.columns if column != "month"),
        None,
    )
    if momentum_column is None:
        raise FrenchDataError("momentum factor column is missing")
    momentum = momentum[["month", momentum_column]].rename(
        columns={momentum_column: "momentum"}
    )
    result = five.merge(momentum, on="month", how="inner")
    result["available_month"] = result["month"] + 1
    return result.sort_values("month").reset_index(drop=True)
