from pathlib import Path
from scipy.stats import weibull_min

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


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

  
    def calculate_wind_speed(self, height, data=None):
        """Calculate wind speed at 10 m or 100 m."""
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
        """Calculate meteorological wind direction in degrees."""
        if data is None:
            data = self.wind_data

        if data is None:
            raise ValueError("Load wind data first.")

        if height not in (10, 100):
            raise ValueError("Height must be 10 or 100 m.")

        u = data[f"u{height}"]
        v = data[f"v{height}"]

        direction = (180 + np.degrees(np.arctan2(u, v))) % 360

        return direction.where((u != 0) | (v != 0))


    def interpolate_components(self, latitude, longitude,
                               start_year=1997, end_year=2008):
        """Interpolate wind components at a chosen location."""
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

        return data[["u10", "v10", "u100", "v100"]].interp(
            latitude=latitude,
            longitude=longitude
        )


    def calculate_wind_speed_at_height(self, height, latitude, longitude,
                                      start_year=1997, end_year=2008):
        """Estimate wind speed at a chosen height using the power law."""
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

        valid = (ws10 > 0) & (ws100 > 0)

        ratio = ws100 / ws10.where(valid)
        alpha = np.log(ratio) / np.log(10)

        estimated = ws100 * (height / 100) ** alpha

        # If the power law cannot be calculated, use the
        # measurement from the nearest available height.
        fallback = ws10 if abs(height - 10) < abs(height - 100) else ws100

        return estimated.where(valid, fallback)


    def fit_weibull(self, height, latitude, longitude,
                    start_year=1997, end_year=2008):
        """Fit a Weibull distribution to wind speeds at a site."""

        wind_speed = self.calculate_wind_speed_at_height(
            height, latitude, longitude, start_year, end_year
        )

        values = wind_speed.values
        values = values[np.isfinite(values) & (values > 0)]

        if values.size < 2:
            raise ValueError("Not enough valid wind speeds for Weibull fitting.")

        k, _, A = weibull_min.fit(values, floc=0)

        return k, A



    def plot_weibull(self, height, latitude, longitude,
                     start_year=1997, end_year=2008):
        """Plot the wind-speed histogram and fitted Weibull PDF."""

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
        """Plot wind direction frequencies in 16 compass sectors."""
        if height <= 0:
            raise ValueError("Height must be greater than zero.")

        site = self.interpolate_components(
            latitude, longitude, start_year, end_year
        )

        direction_height = 10 if height < 55 else 100
        wd = self.calculate_wind_direction(direction_height, data=site)

        directions = wd.values
        directions = directions[np.isfinite(directions)]

        if directions.size == 0:
            raise ValueError("No valid wind directions available.")

        sector_width = 360 / 16
        shifted = (directions + sector_width / 2) % 360

        counts, _ = np.histogram(
            shifted, bins=np.linspace(0, 360, 17)
        )
        frequencies = counts / counts.sum() * 100

        angles = np.deg2rad(np.arange(0, 360, sector_width))

        fig, ax = plt.subplots(subplot_kw={"projection": "polar"})
        ax.bar(angles, frequencies, width=np.deg2rad(sector_width))

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_title(f"Wind rose at {height} m — frequency (%)", pad=20)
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
        """Calculate annual energy production in MWh."""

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

        power = np.interp(
            speeds,
            power_curve["Wind Speed [m/s]"],
            power_curve["Power [kW]"],
            left=0,
            right=0
        )

        return power.sum() / 1000
