from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import geopandas as gpd

from emiproc.exports.microhh import export_to_microhh
from emiproc.grids import WGS84, MicroHHGrid
from emiproc.inventories import Inventory
from emiproc.inventories.cams_global import CAMSGlobal, read_cams_global
from emiproc.inventories.corso import (
    CORSO_TO_CAMS_CATEGORIES,
    CORSO_TO_CAMS_SUBSTANCES,
    CorsoInventory,
)
from emiproc.regrid import remap_inventory
from emiproc.utilities import SEC_PER_YR

# The conservative remapping computes the overlap weights in the inventory CRS
# while the emissions use true cell areas. That makes the exported fluxes agree
# with the analytic value to about 1e-5 rather than to machine precision.
REMAP_RTOL = 1e-4


@pytest.fixture
def cams_file(tmp_path: Path) -> Path:
    """CH4 with an ``ene`` flux of the month number and ``res`` twice that."""
    path = tmp_path / "CAMS-GLOB-ANT_v6.2_methane_2025.nc"
    shape = (12, 2, 2)
    month_factor = np.arange(1, 13, dtype=np.float32)[:, None, None]

    def variable(factor: float, sector: str) -> tuple:
        return (
            ("time", "lat", "lon"),
            np.broadcast_to(factor * month_factor, shape).copy(),
            {
                "units": "kg m-2 s-1",
                "sector_name": sector,
                "long_name": f"Emissions of CH4 for {sector} sector",
                "molecular_weight": np.float32(16.0),
                "molecular_weight_units": "g mole-1",
            },
        )

    xr.Dataset(
        data_vars={
            "ene": variable(1, "ene"),
            "res": variable(2, "res"),
            "sum": variable(3, "sum"),
        },
        coords={
            "time": ("time", np.arange(12), {"units": "months since 2025-01-01"}),
            "lat": [-0.05, 0.05],
            "lon": [-0.05, 0.05],
        },
    ).to_netcdf(path)
    return path


def _grid(size: float = 10_000) -> MicroHHGrid:
    return MicroHHGrid(
        xsize=size, ysize=size, itot=2, jtot=2, lon=0, lat=0, crs="EPSG:3857"
    )


def _point_inventory(
    longitudes: list[float],
    latitudes: list[float],
    sectors: list[str],
    emissions_kg_s: list[float],
    substance: str = "CH4",
) -> Inventory:
    """Build a point source inventory in kg/y."""
    inv = Inventory()
    inv.name = "points"
    inv.year = 2025
    inv.gdf = None
    inv.gdfs = {}
    frame = pd.DataFrame(
        {
            "sector": sectors,
            substance: np.asarray(emissions_kg_s, dtype=float) * SEC_PER_YR,
            "longitude": longitudes,
            "latitude": latitudes,
        }
    )
    for sector, group in frame.groupby("sector"):
        inv.gdfs[str(sector)] = gpd.GeoDataFrame(
            {substance: group[substance].to_numpy()},
            geometry=gpd.points_from_xy(group["longitude"], group["latitude"]),
            crs=WGS84,
        )
    return inv


def _write_corso(directory: Path, catalogue: pd.DataFrame) -> Path:
    """Write a CORSO database with flat profiles and the given catalogue."""

    def write_profile(filename: str, values: np.ndarray) -> None:
        columns = [f"value_{i}" for i in range(values.size)] + ["unused"]
        pd.DataFrame(
            [np.append(values, np.nan)],
            index=pd.Index([1], name="ID"),
            columns=columns,
        ).to_csv(directory / filename, sep=";")

    write_profile("corso_ps_hourly_profiles_v2.0.csv", np.ones(24))
    write_profile("corso_ps_weekly_profiles_v2.0.csv", np.ones(7))
    write_profile("corso_ps_monthly_profiles_v2.0.csv", np.ones(12))
    write_profile("corso_ps_vertical_profiles_v2.0.csv", np.arange(16))
    for column in ["ID_MonthFact", "ID_WeekFact", "ID_HourFact", "ID_VertProf"]:
        catalogue[column] = 1
    catalogue.to_csv(directory / "corso_ps_catalogue_v2.0.csv", sep=";")
    return directory


def _total_rate(ds: xr.Dataset, variable: str) -> float:
    """Exported mass rate in kg/s of the first time step."""
    return float((ds[variable].isel(time=0) * ds["cell_area"]).sum())


def test_export_on_the_grid(cams_file: Path, tmp_path: Path) -> None:
    grid = _grid()
    inv = remap_inventory(
        CAMSGlobal(cams_file), grid, weights_file=tmp_path / "weights"
    )

    output = export_to_microhh(inv, grid, tmp_path / "microhh_emissions")

    assert output.suffix == ".nc"
    assert (tmp_path / "weights.npz").exists()
    with xr.open_dataset(output) as ds:
        assert ds["emi_CH4"].dims == ("time", "category", "y", "x")
        assert ds["emi_CH4"].shape == (12, 2, 2, 2)
        assert ds["category"].values.tolist() == ["ene", "res"]
        np.testing.assert_allclose(ds["x"], [2500, 7500])
        np.testing.assert_allclose(ds["y"], [2500, 7500])
        np.testing.assert_allclose(
            ds["emi_CH4"].isel(time=0, category=0), 1, rtol=REMAP_RTOL
        )
        np.testing.assert_allclose(
            ds["emi_CH4"].isel(time=0, category=1), 2, rtol=REMAP_RTOL
        )
        np.testing.assert_allclose(ds["emi_CH4_total"].isel(time=0), 3, rtol=REMAP_RTOL)
        assert ds["emi_CH4"].attrs["units"] == "kg m-2 s-1"
        assert "molecular_weight" not in ds["emi_CH4"].attrs

        # The target domain lies entirely inside the uniform source field, so
        # the exported mass rate is the source flux times the domain area.
        expected_rate = 1.0 * np.sum(grid.cell_areas)
        exported_rate = (ds["emi_CH4"].isel(time=0, category=0) * ds["cell_area"]).sum()
        np.testing.assert_allclose(exported_rate, expected_rate, rtol=REMAP_RTOL)


def test_export_requires_the_inventory_on_the_grid(
    cams_file: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="remap_inventory"):
        export_to_microhh(CAMSGlobal(cams_file), _grid(), tmp_path / "out.nc")


def test_molecular_weight_is_written(cams_file: Path, tmp_path: Path) -> None:
    cams = CAMSGlobal(cams_file)
    grid = _grid()

    output = export_to_microhh(
        remap_inventory(cams, grid),
        grid,
        tmp_path / "out.nc",
        molecular_weight=cams.molecular_weight,
    )

    with xr.open_dataset(output) as ds:
        assert ds["emi_CH4_total"].attrs["molecular_weight"] == 16.0
        assert ds["emi_CH4"].attrs["molecular_weight_units"] == "g mole-1"


def test_single_time_step_bounds_follow_freq(cams_file: Path, tmp_path: Path) -> None:
    date = datetime(2025, 2, 10, 12)
    grid = _grid()
    inv = remap_inventory(CAMSGlobal(cams_file, date=date), grid)

    monthly = export_to_microhh(
        inv, grid, tmp_path / "monthly.nc", time_range=pd.DatetimeIndex([date])
    )
    daily = export_to_microhh(
        inv,
        grid,
        tmp_path / "daily.nc",
        time_range=pd.DatetimeIndex([date]),
        freq="D",
    )

    with xr.open_dataset(monthly) as ds:
        assert ds.sizes["time"] == 1
        assert pd.Timestamp(ds["time"].values[0]) == date
        # One `freq` ("MS") after the time step.
        assert pd.Timestamp(ds["time_bnds"].values[0, 1]) == datetime(2025, 3, 1, 12)
        # February values of the CAMS file.
        np.testing.assert_allclose(ds["emi_CH4_total"], 6.0, rtol=REMAP_RTOL)
    with xr.open_dataset(daily) as ds:
        assert pd.Timestamp(ds["time_bnds"].values[0, 1]) == datetime(2025, 2, 11, 12)


def test_export_any_inventory_without_profiles(tmp_path: Path) -> None:
    """A plain inventory with no temporal profiles is exported as constant."""
    grid = _grid()
    points = _point_inventory(
        longitudes=[-0.01, 0.01],
        latitudes=[-0.01, 0.01],
        sectors=["power", "power"],
        emissions_kg_s=[1.0, 3.0],
    )

    output = export_to_microhh(
        remap_inventory(points, grid), grid, tmp_path / "points.nc"
    )

    with xr.open_dataset(output) as ds:
        assert ds.sizes["time"] == 1
        assert ds["category"].values.tolist() == ["power"]
        # All 4 kg/s land inside the domain and are conserved.
        np.testing.assert_allclose(_total_rate(ds, "emi_CH4"), 4.0, rtol=REMAP_RTOL)


def test_export_corso_point_sources_to_microhh(tmp_path: Path) -> None:
    """A CORSO point source database can be exported to MicroHH."""
    corso = _write_corso(
        tmp_path,
        pd.DataFrame(
            {
                "plant_name": ["a", "b"],
                "longitude": [-0.01, 0.01],
                "latitude": [-0.01, 0.01],
                "sector": ["power", "cement"],
                "co2_kty": SEC_PER_YR / 1_000_000 * np.array([1.0, 3.0]),
            },
            index=pd.Index([1, 2], name="ID"),
        ),
    )
    inv = CorsoInventory(corso, year=2025)
    grid = _grid()

    output = export_to_microhh(remap_inventory(inv, grid), grid, tmp_path / "corso.nc")

    with xr.open_dataset(output) as ds:
        assert ds["category"].values.tolist() == ["cement", "power"]
        assert ds.sizes["time"] == 12
        # Flat profiles, so every month carries the same 4 kg/s.
        np.testing.assert_allclose(_total_rate(ds, "emi_CO2"), 4.0, rtol=REMAP_RTOL)


def test_output_can_be_rewritten_while_open(cams_file: Path, tmp_path: Path) -> None:
    """An open handle must not block the rewrite, see `write_netcdf`."""
    grid = _grid()
    inv = remap_inventory(CAMSGlobal(cams_file), grid)
    output = export_to_microhh(inv, grid, tmp_path / "out.nc")

    with xr.open_dataset(output) as ds:
        export_to_microhh(inv, grid, tmp_path / "out.nc", add_total=False)
        assert "emi_CH4_total" in ds
    with xr.open_dataset(output) as ds:
        assert "emi_CH4_total" not in ds


@pytest.mark.parametrize("observed_factor", [None, 3.0])
def test_read_subtract_remap_export(tmp_path: Path, observed_factor) -> None:
    """The setup26 workflow, optionally with a plant scaled to observations.

    The MicroHH domain covers the whole CAMS cells, so the export conserves
    the CAMS mass and the subtraction removes exactly the CORSO catalogue
    emissions, whatever the scaling of the point sources.
    """
    co2 = tmp_path / "CAMS-GLOB-ANT_v6.2_co2-excl-short_2025.nc"
    xr.Dataset(
        data_vars={
            sector: (
                ("time", "lat", "lon"),
                np.full((12, 2, 2), value, dtype=np.float32),
                {
                    "units": "kg m-2 s-1",
                    "sector_name": sector,
                    "long_name": f"Emissions of CO2_ex_s_c for {sector} sector",
                },
            )
            # About 1.2e4 and 2.5e4 kg/s per 0.1 degree cell, more than the
            # point sources, so that nothing is clipped.
            for sector, value in [("ene", 1e-4), ("ind", 2e-4)]
        },
        coords={
            "time": ("time", np.arange(12), {"units": "months since 2025-01-01"}),
            "lat": [-0.05, 0.05],
            "lon": [-0.05, 0.05],
        },
    ).to_netcdf(co2)
    corso_dir = tmp_path / "corso"
    corso_dir.mkdir()
    _write_corso(
        corso_dir,
        pd.DataFrame(
            {
                "plant_name": ["plant", "plant", "works"],
                "longitude": [-0.05, -0.04, 0.05],
                "latitude": [-0.05, -0.04, 0.05],
                "sector": ["power", "power", "cement"],
                "co2_kty": SEC_PER_YR / 1e6 * np.array([1000.0, 2000.0, 500.0]),
                "nox_kty": SEC_PER_YR / 1e6 * np.array([1.0, 2.0, 0.5]),
            },
            index=pd.Index([1, 2, 3], name="ID"),
        ),
    )
    grid = _grid(size=30_000)
    bbox = grid.bbox_wgs84
    date = datetime(2025, 8, 12)

    cams = read_cams_global([co2], bbox=bbox, date=date)
    corso = CorsoInventory(corso_dir, bbox=bbox)
    if observed_factor is not None:
        # 3000 t/y in the catalogue for "plant".
        corso.scale_plant("plant", observed=observed_factor * 3000.0 * SEC_PER_YR / 1e3)
    reference = export_to_microhh(
        remap_inventory(cams, grid),
        grid,
        tmp_path / "reference.nc",
        time_range=pd.DatetimeIndex([date]),
    )
    # CAMS holds the catalogue values, here of the month that was read.
    cams.subtract(
        corso.unscaled().for_month(date),
        category_mapping=CORSO_TO_CAMS_CATEGORIES,
        substance_mapping=CORSO_TO_CAMS_SUBSTANCES,
    )
    output = export_to_microhh(
        remap_inventory(cams, grid, weights_file=tmp_path / "w"),
        grid,
        tmp_path / "cams_co2_microhh.nc",
        time_range=pd.DatetimeIndex([date]),
    )

    with xr.open_dataset(reference) as before, xr.open_dataset(output) as after:
        removed = _total_rate(before, "emi_CO2_total") - _total_rate(
            after, "emi_CO2_total"
        )
        # 1000 + 2000 + 500 kg/s of the catalogue, independent of the scaling.
        np.testing.assert_allclose(removed, 3500.0, rtol=REMAP_RTOL)
        removed_ene = before["emi_CO2"].sel(category="ene") - after["emi_CO2"].sel(
            category="ene"
        )
        np.testing.assert_allclose(
            float((removed_ene.isel(time=0) * after["cell_area"]).sum()),
            3000.0,
            rtol=REMAP_RTOL,
        )

    # The point sources given to MicroHH carry the scaled emissions.
    factor = 1.0 if observed_factor is None else observed_factor
    assert corso.get_emission(1, "co2", date) == pytest.approx(1000.0 * factor)
    assert corso.get_emission(3, "co2", date) == pytest.approx(500.0)
