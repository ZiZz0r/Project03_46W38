from pathlib import Path

import xarray as xr
import numpy as np

class WindResourceAssessment:
    """Analyse wind resource data from ERA5 files."""

    def __init__(self, input_folder="inputs"):
        self.input_folder = Path(input_folder)
        self.wind_data = None

    def load_wind_data(self):
        """Load and combine the provided NetCDF files."""
        files = sorted(self.input_folder.glob("*.nc"))

        if not files:
            raise FileNotFoundError("No NetCDF files found.")

        datasets = []

        for file in files:
            with xr.open_dataset(file) as dataset:
                datasets.append(dataset.load())

        self.wind_data = xr.concat(datasets, dim="time")

        return self.wind_data

    def calculate_wind_speed(self, height):
        """Calculate wind speed at 10 m or 100 m."""
        if self.wind_data is None:
            raise ValueError("Load wind data first.")

        if height not in (10, 100):
            raise ValueError("Height must be 10 or 100 m.")

        u = self.wind_data[f"u{height}"]
        v = self.wind_data[f"v{height}"]

        return np.hypot(u, v)

    def calculate_wind_direction(self, height):
        """Calculate meteorological wind direction in degrees."""
        if self.wind_data is None:
            raise ValueError("Load wind data first.")

        if height not in (10, 100):
            raise ValueError("Height must be 10 or 100 m.")

        u = self.wind_data[f"u{height}"]
        v = self.wind_data[f"v{height}"]

        direction = (180 + np.degrees(np.arctan2(u, v))) % 360

        return direction.where((u != 0) | (v != 0))    