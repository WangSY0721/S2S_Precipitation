"""Readers for initialization-time MJO, ENSO, IOD and IOBM indices."""
import csv
from datetime import datetime
from datetime import timedelta
import glob
import math
import os
import re
import calendar


LEGACY_CLIMATE_INDEX_NAMES = ("mjo_rmm1", "mjo_rmm2", "nino34_ssta")
CLIMATE_INDEX_NAMES = LEGACY_CLIMATE_INDEX_NAMES + ("iod", "iobm_index")
DEFAULT_OISST_FILE = ("/home/bingxing2/home/scx7exf/OISST/"
                      "oisst_iod_iobm_1981_2026_base1991_2020_weekly.csv")


def _date_key(year, month, day):
    return datetime(int(year), int(month), int(day)).strftime("%Y%m%d")


def _read_enso(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"ENSO index file not found: {path}; set S2S_ENSO_FILE")
    values = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Date", "Nino34_SSTA"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"ENSO CSV must contain {sorted(required)} columns: {path}")
        for row in reader:
            key = datetime.strptime(row["Date"].strip(), "%Y-%m-%d").strftime("%Y%m%d")
            value = float(row["Nino34_SSTA"])
            if math.isfinite(value):
                if key in values and values[key] != value:
                    raise ValueError(f"Conflicting ENSO values for {key} in {path}")
                values[key] = value
    if not values:
        raise ValueError(f"No valid ENSO values in {path}")
    return values


def _read_mjo(directory):
    paths = sorted(glob.glob(os.path.join(directory, "RMM.NCEP.variable.*.txt")))
    if not paths:
        raise FileNotFoundError(
            f"No RMM.NCEP.variable.YEAR.txt files found in {directory}; "
            "set S2S_MJO_DIR")
    values = {}
    for path in paths:
        match = re.fullmatch(r"RMM\.NCEP\.variable\.(\d{4})\.txt",
                             os.path.basename(path))
        if match is None:
            raise ValueError(f"Unexpected annual MJO filename: {path}")
        year = int(match.group(1))
        with open(path, "r", encoding="utf-8-sig") as stream:
            rows = [line.replace(",", " ").split()
                    for line in stream if line.strip()]
        expected_days = 366 if calendar.isleap(year) else 365
        if len(rows) != expected_days:
            raise ValueError(
                f"{path} has {len(rows)} nonempty rows; expected {expected_days} "
                f"daily records for {year}. Cannot safely align rows to dates.")
        first_day = datetime(year, 1, 1)
        for row_index, fields in enumerate(rows):
            if len(fields) < 2:
                raise ValueError(
                    f"{path}:{row_index + 1} has fewer than 2 columns; "
                    "RMM1 and RMM2 are required")
            try:
                key = (first_day + timedelta(days=row_index)).strftime("%Y%m%d")
                # The first two columns are the confirmed RMM1 and RMM2 values.
                rmm1, rmm2 = float(fields[0]), float(fields[1])
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"Cannot parse RMM1/RMM2 in {path}:{row_index + 1}") from exc
            # Ignore non-finite values and obvious missing-value sentinels.
            if not (math.isfinite(rmm1) and math.isfinite(rmm2)):
                continue
            if abs(rmm1) > 20 or abs(rmm2) > 20:
                continue
            row = (rmm1, rmm2)
            if key in values and values[key] != row:
                raise ValueError(
                    f"Conflicting MJO values for {key} at {path}:{row_index + 1}")
            values[key] = row
    if not values:
        raise ValueError(f"No valid daily RMM1/RMM2 rows found in {directory}")
    return values


def _read_oisst(path):
    """Read weekly Indian Ocean indices, including six-day weeks."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"IOD/IOBM index file not found: {path}; set S2S_OISST_FILE")
    values = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"time", "iod", "iobm_index"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"IOD/IOBM CSV must contain {sorted(required)} columns: {path}")
        for row_number, row in enumerate(reader, 2):
            try:
                key = datetime.strptime(row["time"].strip(), "%Y-%m-%d").strftime("%Y%m%d")
                iod = float(row["iod"])
                iobm = float(row["iobm_index"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid IOD/IOBM row {row_number} in {path}") from exc
            if not (math.isfinite(iod) and math.isfinite(iobm)):
                raise ValueError(f"Non-finite IOD/IOBM row {row_number} in {path}")
            if key in values:
                raise ValueError(f"Duplicate IOD/IOBM date {key} in {path}")
            values[key] = (iod, iobm)
    if not values:
        raise ValueError(f"No IOD/IOBM values in {path}")
    return values


class ClimateIndexReader:
    """Return preceding-season ocean indices and latest available MJO."""

    def __init__(self, enso_path=None, mjo_dir=None, oisst_path=None,
                 include_indian_ocean=False):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.enso_path = enso_path or os.environ.get(
            "S2S_ENSO_FILE", os.path.join(project_root, "ENSO", "nino34.csv"))
        self.mjo_dir = mjo_dir or os.environ.get(
            "S2S_MJO_DIR", os.path.expanduser("~/CRA_Truth/data/MJO"))
        self.enso = _read_enso(self.enso_path)
        self.mjo = _read_mjo(self.mjo_dir)
        self.enso_dates = sorted(self.enso)
        self.mjo_dates = sorted(self.mjo)
        self.include_indian_ocean = bool(include_indian_ocean)
        self.oisst_path = None
        self.oisst = {}
        self.oisst_dates = []
        if self.include_indian_ocean:
            self.oisst_path = oisst_path or os.environ.get(
                "S2S_OISST_FILE", DEFAULT_OISST_FILE)
            self.oisst = _read_oisst(self.oisst_path)
            self.oisst_dates = sorted(self.oisst)

    @staticmethod
    def _previous(series, dates, init_date, name):
        # Strictly earlier avoids treating an index stamped on the initialization
        # date as available before that day's forecast was issued.
        import bisect
        position = bisect.bisect_left(dates, str(init_date)) - 1
        if position < 0:
            raise ValueError(f"No {name} value available before initialization {init_date}")
        return series[dates[position]]

    def values_before(self, init_date):
        rmm1, rmm2 = self._previous(self.mjo, self.mjo_dates, init_date, "MJO")
        year = int(str(init_date)[:4])
        nino34 = self._season_mean(
            self.enso, ((year-1, 12), (year, 1), (year, 2)), init_date, "ENSO DJF")
        values = (rmm1, rmm2, nino34)
        if self.include_indian_ocean:
            iod = self._season_mean(
                self.oisst, ((year-1, 9), (year-1, 10), (year-1, 11)),
                init_date, "IOD SON", column=0)
            iobm = self._season_mean(
                self.oisst, ((year, 3), (year, 4)), init_date,
                "IOBM MA", column=1)
            values += (iod, iobm)
        return values

    @staticmethod
    def _season_mean(series, months, init_date, name, column=None):
        selected = []
        for year, month in months:
            values = [value if column is None else value[column]
                      for date, value in series.items()
                      if date[:6] == f"{year:04d}{month:02d}" and date < str(init_date)]
            if not values:
                raise ValueError(f"Missing {name} observations for {year:04d}-{month:02d} before {init_date}")
            selected.extend(values)
        return sum(selected) / len(selected)

    def has_values_before(self, init_date):
        """Whether both sources have at least one record before this date."""
        import bisect
        date = str(init_date)
        if bisect.bisect_left(self.mjo_dates, date) <= 0:
            return False
        try:
            self.values_before(date)
            return True
        except ValueError:
            return False
