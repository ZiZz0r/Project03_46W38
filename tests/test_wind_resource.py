import pytest

from src.wind_resource import WindResourceAssessment

""" Negative and positive tests for the WindResourceAssessment class. """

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
