import pytest
import xarray as xr
import numpy as np

from src.wind_resource import WindResourceAssessment


def test_missing_netcdf_files(tmp_path):
    """Check that missing NetCDF files raise an error."""
    wind = WindResourceAssessment(input_folder=tmp_path)

    with pytest.raises(FileNotFoundError):
        wind.load_wind_data()



def test_load_era5_files():
    """Check that all ERA5 files load and combine correctly."""
    wind = WindResourceAssessment()
    dataset = wind.load_wind_data()

    assert dataset.sizes["time"] == 105192
    assert dataset.sizes["latitude"] == 2
    assert dataset.sizes["longitude"] == 2

    assert "u10" in dataset
    assert "v10" in dataset
    assert "u100" in dataset
    assert "v100" in dataset



def test_calculate_wind_speed():
    """Check wind speed using known wind components."""
    wind = WindResourceAssessment()

    wind.wind_data = xr.Dataset({
        "u100": ("time", [3.0]),
        "v100": ("time", [4.0])
    })

    result = wind.calculate_wind_speed(100)

    assert result.item() == pytest.approx(5.0)



def test_calculate_wind_direction():
    """Check wind direction and calm wind conditions."""
    wind = WindResourceAssessment()

    wind.wind_data = xr.Dataset({
        "u100": ("time", [-5.0, 0.0]),
        "v100": ("time", [0.0, 0.0])
    })

    result = wind.calculate_wind_direction(100)

    assert result.isel(time=0).item() == pytest.approx(90.0)
    assert result.isel(time=1).isnull().item()



def test_interpolate_components():
    """Check bilinear interpolation at the centre of a grid."""
    wind = WindResourceAssessment()

    wind.wind_data = xr.Dataset(
        {
            "u10": (("time", "latitude", "longitude"),
                    [[[2, 6], [10, 14]]]),
            "v10": (("time", "latitude", "longitude"),
                    [[[1, 1], [1, 1]]]),
            "u100": (("time", "latitude", "longitude"),
                     [[[10, 20], [30, 40]]]),
            "v100": (("time", "latitude", "longitude"),
                     [[[0, 0], [0, 0]]]),
        },
        coords={
            "time": [np.datetime64("2005-01-01")],
            "latitude": [55.75, 55.5],
            "longitude": [7.75, 8.0],
        },
    )

    site = wind.interpolate_components(55.625, 7.875, 2005, 2005)

    assert site["u10"].item() == pytest.approx(8.0)
    assert site["v10"].item() == pytest.approx(1.0)
    assert site["u100"].item() == pytest.approx(25.0)
    assert site["v100"].item() == pytest.approx(0.0)

    ws = wind.calculate_wind_speed(100, data=site)
    wd = wind.calculate_wind_direction(100, data=site)

    assert ws.item() == pytest.approx(25.0)
    assert wd.item() == pytest.approx(270.0)



def test_interpolation_outside_grid():
    """Reject locations outside the ERA5 grid."""
    wind = WindResourceAssessment()

    wind.wind_data = xr.Dataset(
        coords={
            "latitude": [55.5, 55.75],
            "longitude": [7.75, 8.0],
        }
    )

    with pytest.raises(ValueError, match="outside the ERA5 grid"):
        wind.interpolate_components(55.625, 8.10)

    with pytest.raises(ValueError, match="outside the ERA5 grid"):
        wind.interpolate_components(56.0, 7.875)



def test_wind_speed_at_height():
    """Check power law using known wind speeds."""
    wind = WindResourceAssessment()

    dims = ("time", "latitude", "longitude")

    wind.wind_data = xr.Dataset(
        {
            "u10": (dims, [[[6, 6], [6, 6]]]),
            "v10": (dims, [[[0, 0], [0, 0]]]),
            "u100": (dims, [[[9, 9], [9, 9]]]),
            "v100": (dims, [[[0, 0], [0, 0]]]),
        },
        coords={
            "time": [np.datetime64("2005-01-01")],
            "latitude": [55.5, 55.75],
            "longitude": [7.75, 8.0],
        },
    )

    ws150 = wind.calculate_wind_speed_at_height(
        150, 55.625, 7.875, 2005, 2005
    )

    assert ws150.item() == pytest.approx(9.67, abs=0.01)

    ws10 = wind.calculate_wind_speed_at_height(
        10, 55.625, 7.875, 2005, 2005
    )
    ws100 = wind.calculate_wind_speed_at_height(
        100, 55.625, 7.875, 2005, 2005
    )

    assert ws10.item() == pytest.approx(6.0)
    assert ws100.item() == pytest.approx(9.0)

    with pytest.raises(ValueError, match="Height must be greater than zero"):
        wind.calculate_wind_speed_at_height(0, 55.625, 7.875, 2005, 2005)    

    # Change all wind components to zero (calm conditions)
    wind.wind_data = wind.wind_data * 0

    ws10 = wind.calculate_wind_speed_at_height(10, 55.625, 7.875, 2005, 2005)
    ws100 = wind.calculate_wind_speed_at_height(100, 55.625, 7.875, 2005, 2005)
    ws150 = wind.calculate_wind_speed_at_height(150, 55.625, 7.875, 2005, 2005)

    assert ws10.item() == 0
    assert ws100.item() == 0
    assert ws150.item() == 0    



def test_fit_weibull():
    """Check Weibull fitting for the supplied ERA5 data."""
    wind = WindResourceAssessment()
    wind.load_wind_data()

    k, A = wind.fit_weibull(100, 55.625, 7.875, 2005, 2008)

    assert k == pytest.approx(2.26, abs=0.05)
    assert A == pytest.approx(10.99, abs=0.05)



def test_plot_weibull(tmp_path, monkeypatch):
    """Check that the Weibull plot is saved."""
    wind = WindResourceAssessment()
    wind.load_wind_data()

    monkeypatch.chdir(tmp_path)

    wind.plot_weibull(100, 55.625, 7.875, 2005, 2005)

    assert (tmp_path / "outputs" / "weibull_fit.png").is_file()


def test_plot_wind_rose(tmp_path, monkeypatch):
    """Check that the wind rose is saved and frequencies total 100%."""
    wind = WindResourceAssessment()
    wind.load_wind_data()

    monkeypatch.chdir(tmp_path)

    frequencies = wind.plot_wind_rose(
        100, 55.625, 7.875, 2005, 2005
    )

    assert len(frequencies) == 16
    assert frequencies.sum() == pytest.approx(100.0)
    assert (tmp_path / "outputs" / "wind_rose.png").is_file()




def test_calculate_aep():
    """Check AEP calculations, hourly data, and leap years."""
    wind = WindResourceAssessment()
    wind.load_wind_data()

    # Verify hourly measurements for a normal year and leap year.
    for year, expected_hours in [(2005, 8760), (2008, 8784)]:
        ws = wind.calculate_wind_speed_at_height(
            90, 55.625, 7.875, year, year
        )

        # Check the expected number of hourly measurements.
        assert ws.sizes["time"] == expected_hours

        # Check that consecutive measurements are one hour apart.
        assert np.all(
            np.diff(ws.time.values) == np.timedelta64(1, "h")
        )

    # Calculate AEP for both reference turbines.
    aep_5mw = wind.calculate_aep(
        "5MW", 55.625, 7.875, 2005
    )

    aep_15mw = wind.calculate_aep(
        "15MW", 55.625, 7.875, 2005
    )

    # Compare against our previously calculated AEP.
    assert aep_5mw == pytest.approx(25084.66, abs=0.1)

    # AEP must be positive and cannot exceed rated production.
    assert 0 < aep_5mw <= 5 * 8760
    assert 0 < aep_15mw <= 15 * 8760

    # Check AEP calculation for a leap year.
    aep_2008 = wind.calculate_aep(
        "5MW", 55.625, 7.875, 2008
    )

    assert 0 < aep_2008 <= 5 * 8784

    # Reject an unsupported turbine.
    with pytest.raises(ValueError):
        wind.calculate_aep("20MW", 55.625, 7.875, 2005)

