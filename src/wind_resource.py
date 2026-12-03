
from pathlib import Path

import xarray as xr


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
