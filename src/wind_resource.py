"""ERA5 wind resource assessment and turbine energy estimates."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import weibull_min


class WindResourceAssessment:
    """Analyse ERA5 wind data and estimate turbine energy production."""

    def __init__(self, input_folder="inputs"):
        """Set the directory containing ERA5 and turbine input files."""
        self.input_folder = Path(input_folder)
        self.wind_data = None

    def load_wind_data(self):
        """Load ERA5 NetCDF files and combine them along the time axis."""
        files = sorted(self.input_folder.glob("*.nc"))

        if not files:
            raise FileNotFoundError("No NetCDF files found.")

        # Read data into memory before each file is closed.
        datasets = []

        for file in files:
            with xr.open_dataset(file) as dataset:
                datasets.append(dataset.load())

        self.wind_data = xr.concat(datasets, dim="time")

        return self.wind_data

    def calculate_wind_speed(self, height, data=None):
        """Calculate wind speed from u and v components (m/s)."""
        if data is None:
            data = self.wind_data

        if data is None:
            raise ValueError("Load wind data first.")

        if height not in (10, 100):
            raise ValueError("Height must be 10 or 100 m.")

        u = data[f"u{height}"]
        v = data[f"v{height}"]

        return np.hypot(u, v)

    def calculate_wind_direction(self, height, data=None):
        """Calculate meteorological wind-from direction (degrees)."""
        if data is None:
            data = self.wind_data

        if data is None:
            raise ValueError("Load wind data first.")

        if height not in (10, 100):
            raise ValueError("Height must be 10 or 100 m.")

        u = data[f"u{height}"]
        v = data[f"v{height}"]

        # atan2(u, v) gives the flow direction; +180 gives the wind-from direction.
        direction = (180 + np.degrees(np.arctan2(u, v))) % 360

        # Wind direction is undefined during calm conditions.
        return direction.where((u != 0) | (v != 0))

    def interpolate_components(self, latitude, longitude,
                               start_year=1997, end_year=2008):
        """Interpolate wind components to a chosen location and time period."""
        if self.wind_data is None:
            raise ValueError("Load wind data first.")

        lat_min = self.wind_data.latitude.min().item()
        lat_max = self.wind_data.latitude.max().item()
        lon_min = self.wind_data.longitude.min().item()
        lon_max = self.wind_data.longitude.max().item()

        if not (lat_min <= latitude <= lat_max and
                lon_min <= longitude <= lon_max):
            raise ValueError("Location is outside the ERA5 grid.")

        data = self.wind_data.sel(
            time=slice(f"{start_year}-01-01", f"{end_year}-12-31")
        )

        # Interpolate u/v, not angles: directions wrap from 360 back to 0.
        return data[["u10", "v10", "u100", "v100"]].interp(
            latitude=latitude,
            longitude=longitude
        )

    def calculate_wind_speed_at_height(self, height, latitude, longitude,
                                      start_year=1997, end_year=2008):
        """Estimate wind speed at any positive height using the power law."""
        if height <= 0:
            raise ValueError("Height must be greater than zero.")

        site = self.interpolate_components(
            latitude, longitude, start_year, end_year
        )

        ws10 = self.calculate_wind_speed(10, data=site)
        ws100 = self.calculate_wind_speed(100, data=site)

        if height == 10:
            return ws10
        if height == 100:
            return ws100

        # Zero reference wind speeds make the shear exponent undefined.
        valid = (ws10 > 0) & (ws100 > 0)

        # Calculate an individual shear exponent for every valid hour.
        ratio = ws100 / ws10.where(valid)
        alpha = np.log(ratio) / np.log(10)

        # Apply the power-law profile using the 100 m wind speed.
        estimated = ws100 * (height / 100) ** alpha

        # Fallback is an approximation when shear cannot be calculated.
        fallback = ws10 if abs(height - 10) < abs(height - 100) else ws100

        return estimated.where(valid, fallback)

    def fit_weibull(self, height, latitude, longitude,
                    start_year=1997, end_year=2008):
        """Fit the two-parameter Weibull distribution to positive wind speeds.

        Return shape k (-) and scale A (m/s).
        """
        wind_speed = self.calculate_wind_speed_at_height(
            height, latitude, longitude, start_year, end_year
        )

        values = wind_speed.values
        values = values[np.isfinite(values) & (values > 0)]

        if values.size < 2:
            raise ValueError("Not enough valid wind speeds for Weibull fitting.")

        # Fix location at zero to fit only Weibull k and A.
        k, _, A = weibull_min.fit(values, floc=0)

        return k, A

    def plot_weibull(self, height, latitude, longitude,
                     start_year=1997, end_year=2008):
        """Save a wind-speed histogram and fitted Weibull curve."""
        wind_speed = self.calculate_wind_speed_at_height(
            height, latitude, longitude, start_year, end_year
        )

        values = wind_speed.values
        values = values[np.isfinite(values)]

        k, A = self.fit_weibull(
            height, latitude, longitude, start_year, end_year
        )

        x = np.linspace(0, values.max(), 200)
        pdf = weibull_min.pdf(x, k, loc=0, scale=A)

        fig, ax = plt.subplots()
        # Normalise the histogram for comparison with the Weibull PDF.
        ax.hist(values, bins=30, density=True,
                alpha=0.6, label="ERA5-derived wind speeds")
        ax.plot(x, pdf, label="Weibull fit")

        ax.set_xlabel("Wind speed (m/s)")
        ax.set_ylabel("Probability density (per m/s)")
        ax.set_title(f"Weibull distribution at {height} m")
        ax.legend()

        Path("outputs").mkdir(exist_ok=True)
        fig.savefig("outputs/weibull_fit.png")
        plt.close(fig)

    def plot_wind_rose(self, height, latitude, longitude,
                       start_year=1997, end_year=2008):
        """Save a 16-sector wind rose of direction frequencies (%)."""
        if height <= 0:
            raise ValueError("Height must be greater than zero.")

        site = self.interpolate_components(
            latitude, longitude, start_year, end_year
        )

        # 55 m is halfway between the two available direction heights.
        direction_height = 10 if height < 55 else 100
        wd = self.calculate_wind_direction(direction_height, data=site)

        directions = wd.values
        directions = directions[np.isfinite(directions)]

        if directions.size == 0:
            raise ValueError("No valid wind directions available.")

        sector_width = 360 / 16
        # Centre the first compass sector on north (0 degrees).
        shifted = (directions + sector_width / 2) % 360

        counts, _ = np.histogram(
            shifted, bins=np.linspace(0, 360, 17)
        )
        # Express each sector as a percentage of valid wind directions.
        frequencies = counts / counts.sum() * 100

        angles = np.deg2rad(np.arange(0, 360, sector_width))

        fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
        ax.bar(angles, frequencies, width=np.deg2rad(sector_width))

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_title(f"Wind rose at {height} m - Frequency (%)", pad=20)
        ax.set_rlabel_position(22.5)

        Path("outputs").mkdir(exist_ok=True)
        fig.savefig(
            "outputs/wind_rose.png",
            bbox_inches="tight",
            pad_inches=0.3
        )
        plt.close(fig)

        return frequencies

    def calculate_aep(self, turbine, latitude, longitude, year):
        """Calculate gross AEP (MWh) from hourly turbine power output.

        Assume hourly samples, 100% availability, and no energy losses.
        """
        turbines = {
            "5MW": ("NREL_Reference_5MW_126.csv", 90),
            "15MW": ("NREL_Reference_15MW_240.csv", 150)
        }

        if turbine not in turbines:
            raise ValueError("Turbine must be '5MW' or '15MW'.")

        if not 1997 <= year <= 2008:
            raise ValueError("Year must be between 1997 and 2008.")

        filename, hub_height = turbines[turbine]
        power_curve = pd.read_csv(self.input_folder / filename)

        wind_speed = self.calculate_wind_speed_at_height(
            hub_height, latitude, longitude, year, year
        )

        speeds = wind_speed.values

        if not np.all(np.isfinite(speeds)):
            raise ValueError("Wind speeds contain invalid values.")

        # Interpolate hourly power; below/above the supplied curve return zero.
        power = np.interp(
            speeds,
            power_curve["Wind Speed [m/s]"],
            power_curve["Power [kW]"],
            left=0,
            right=0
        )

        # Each sample represents 1 hour: sum kWh and convert to MWh.
        return power.sum() / 1000
