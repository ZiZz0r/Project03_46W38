"""Run a complete ERA5 wind resource assessment."""

import os
import sys
from pathlib import Path

# Locate the project folder, regardless of which PC is used.
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.wind_resource import WindResourceAssessment


def main():
    """To demonstrate the project's eight functional requirements."""

    # Study location and year
    latitude = 55.625
    longitude = 7.875
    year = 2005

    # Ensure output files are saved in the project folder.
    os.chdir(project_root)

    wind = WindResourceAssessment()
    wind.load_wind_data()

    site = wind.interpolate_components(
        latitude, longitude, year, year
    )

    hours = site.sizes["time"]

    print("WIND RESOURCE ASSESSMENT")
    print(f"Location: {latitude} N, {longitude} E")
    print(f"Year: {year} ({hours} hourly observations)")

    # Wind speed and direction at reference heights
    print("\nWind conditions:")

    for height in (10, 100):
        ws = wind.calculate_wind_speed(height, data=site)
        wd = wind.calculate_wind_direction(height, data=site)

        print(
            f"{height} m: mean WS = {ws.mean().item():.2f} m/s, "
            f"first-hour WD = {wd.isel(time=0).item():.1f} degrees"
        )

    # Wind speed at turbine hub heights
    print("\nHub-height wind speeds:")

    for height in (90, 150):
        ws = wind.calculate_wind_speed_at_height(
            height, latitude, longitude, year, year
        )
        print(f"{height} m: {ws.mean().item():.2f} m/s")

    # Weibull fitting and plots
    k, A = wind.fit_weibull(
        90, latitude, longitude, year, year
    )

    print(f"\nWeibull parameters at 90 m: k = {k:.2f}, A = {A:.2f} m/s")

    wind.plot_weibull(
        90, latitude, longitude, year, year
    )

    wind.plot_wind_rose(
        100, latitude, longitude, year, year
    )

    # Annual energy production
    print("\nAnnual energy production:")

    for turbine, rated_mw in [("5MW", 5), ("15MW", 15)]:
        aep = wind.calculate_aep(
            turbine, latitude, longitude, year
        )

        capacity_factor = aep / (rated_mw * hours) * 100

        print(
            f"NREL {turbine}: {aep:.2f} MWh, "
            f"capacity factor = {capacity_factor:.1f}%"
        )

    print("\nPlots saved in outputs/")


if __name__ == "__main__":
    main()
