
# Wind Resource Assessment Using ERA5

Final project for DTU course 46W38 — Practical Programming for Wind Energy Professionals.

## 1. Project Overview

This project implements a Python module for wind resource assessment using hourly ERA5 reanalysis data from 1997–2008 near the Horns Rev offshore wind farm in Denmark.

The module calculates wind speed and direction, performs spatial and vertical interpolation, fits Weibull distributions, generates wind resource plots, and estimates Annual Energy Production (AEP) for the NREL 5 MW and 15 MW reference turbines.

## 2. Project Architecture

The project uses one main class, `WindResourceAssessment`, implemented in `src/wind_resource.py`.

```mermaid
flowchart TD
    A["ERA5 NetCDF data"] --> C["WindResourceAssessment"]
    B["NREL turbine power curves"] --> C
    D["examples/main.py"] --> C
    C --> E["Wind analysis"]
    E --> F["Weibull fitting"]
    E --> G["Wind rose"]
    E --> H["AEP calculation"]
    F --> I["Plots and numerical results"]
    G --> I
    H --> I
    J["tests/test_wind_resource.py"] -.-> C
```

Project structure:

    Project03_46W38/
    ├── inputs/              # ERA5 data and turbine power curves
    ├── outputs/             # Generated plots
    ├── src/
    │   └── wind_resource.py
    ├── tests/
    │   └── test_wind_resource.py
    ├── examples/
    │   └── main.py
    ├── requirements.txt
    ├── .gitignore
    ├── LICENSE
    └── README.md

## 3. Methods and Calculations

The `WindResourceAssessment` class provides nine methods:

| Method | Purpose |
|---|---|
| `load_wind_data()` | Load and combine ERA5 NetCDF files |
| `calculate_wind_speed()` | Calculate wind speed from u and v |
| `calculate_wind_direction()` | Calculate meteorological wind direction |
| `interpolate_components()` | Spatially interpolate wind components |
| `calculate_wind_speed_at_height()` | Estimate wind speed using the power law |
| `fit_weibull()` | Fit Weibull shape and scale parameters |
| `plot_weibull()` | Plot histogram and Weibull distribution |
| `plot_wind_rose()` | Plot frequencies in 16 direction sectors |
| `calculate_aep()` | Estimate annual energy production |

Wind components are interpolated before calculating wind speed and direction. The wind shear exponent is derived from the 10 m and 100 m wind speeds, with a fallback to the nearest reference height when the exponent is undefined.

Weibull fitting uses maximum likelihood estimation. AEP is calculated by interpolating hourly hub-height wind speeds against the supplied turbine power curves and summing the hourly energy production.

## 4. Installation and Usage

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

Run the complete assessment:

```bash
python examples/main.py
```

The example evaluates 2005 at 55.625°N, 7.875°E and generates:

- `outputs/weibull_fit.png`
- `outputs/wind_rose.png`

## 5. Example Results

| Parameter | Result |
|---|---:|
| Mean wind speed at 10 m | 7.91 m/s |
| Mean wind speed at 100 m | 9.79 m/s |
| Weibull k at 90 m | 2.37 |
| Weibull A at 90 m | 10.92 m/s |

| Turbine | Hub height | AEP | Capacity factor |
|---|---:|---:|---:|
| NREL 5 MW | 90 m | 25,084.66 MWh | 57.3% |
| NREL 15 MW | 150 m | 82,374.49 MWh | 62.7% |

## 6. Testing and Limitations

Run the automated tests:

```bash
python -m pytest -v tests/test_wind_resource.py
```

The project contains 11 tests covering data loading, wind calculations, interpolation, Weibull fitting, plot generation, AEP and selected edge cases.

AEP estimates assume hourly data, 100% turbine availability and no wake, electrical or operational losses. Results are based on ERA5 reanalysis rather than site measurements.

Data and project requirements are provided by DTU 46W38, ECMWF ERA5 and NREL reference turbine power curves.
