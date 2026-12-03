import pytest
import xarray as xr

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