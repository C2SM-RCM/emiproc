from pathlib import Path

import numpy as np
from datetime import datetime

import pandas as pd
import pytest
import xarray as xr

import geopandas as gpd

from emiproc.exports.utils import get_temporally_scaled_array
from emiproc.grids import WGS84
from emiproc.inventories import Inventory
from emiproc.inventories.cams_global import CAMSGlobal, read_cams_global
from emiproc.utilities import SEC_PER_YR


@pytest.fixture
def cams_file(tmp_path: Path) -> Path:
    path = tmp_path / "CAMS-GLOB-ANT_v6.2_methane_2025.nc"
    shape = (12, 2, 2)
    month_factor = np.arange(1, 13, dtype=np.float32)[:, None, None]
    ds = xr.Dataset(
        data_vars={
            "ene": (
                ("time", "lat", "lon"),
                np.broadcast_to(month_factor, shape).copy(),
                {
                    "units": "kg m-2 s-1",
                    "sector_name": "Power generation",
                    "long_name": "Emissions of CH4 for ene sector",
                },
            ),
            "res": (
                ("time", "lat", "lon"),
                np.broadcast_to(2 * month_factor, shape).copy(),
                {
                    "units": "kg m-2 s-1",
                    "sector_name": "Residential buildings",
                    "long_name": "Emissions of CH4 for res sector",
                },
            ),
            "sum": (
                ("time", "lat", "lon"),
                np.broadcast_to(3 * month_factor, shape).copy(),
                {
                    "units": "kg m-2 s-1",
                    "sector_name": "Sum of sectors",
                    "long_name": "Emissions of CH4 for sum of sectors",
                },
            ),
        },
        coords={
            "time": ("time", np.arange(12), {"units": "months since 2025-01-01"}),
            "lat": [-0.05, 0.05],
            "lon": [-0.05, 0.05],
        },
    )
    ds.to_netcdf(path)
    return path


def test_import_cams_global(cams_file: Path) -> None:
    inventory = CAMSGlobal(cams_file)

    assert inventory.year == 2025
    assert inventory.substance_name == "CH4"
    assert inventory.monthly_flux.dims == ("time", "category", "cell")
    assert inventory.monthly_flux.shape == (12, 2, 4)
    assert list(inventory.monthly_flux.category.values) == ["ene", "res"]
    assert pd.Timestamp(inventory.monthly_flux.time.values[0]).month == 1
    assert np.all(inventory.monthly_flux.sel(category="ene").isel(time=0) == 1)


def test_import_accepts_float32_coordinate_roundoff(tmp_path: Path) -> None:
    ds = xr.Dataset(
        data_vars={
            "sum": (
                ("time", "lat", "lon"),
                np.ones((12, 4, 2), dtype=np.float32),
                {
                    "units": "kg m-2 s-1",
                    "long_name": "Emissions of CH4 for sum of sectors",
                },
            )
        },
        coords={
            "time": ("time", np.arange(12), {"units": "months since 2025-01-01"}),
            "lon": np.array([8.35, 8.45], dtype=np.float32),
            "lat": np.array([47.15, 47.25, 47.35, 47.45], dtype=np.float32),
        },
    )
    # These are nominal 0.1 degree increments, but their float32 differences
    # are not necessarily equal within RegularGrid's default tolerance.
    path = tmp_path / "CAMS-GLOB-ANT_v6.2_methane_2025_float32.nc"
    ds.to_netcdf(path)

    inventory = CAMSGlobal(path, variables=["sum"])

    assert inventory.grid.dx == pytest.approx(0.1)
    assert inventory.grid.dy == pytest.approx(0.1)


def _point_inventory(
    longitudes: list[float],
    latitudes: list[float],
    sectors: list[str],
    emissions_kg_s: list[float],
    substance: str = "CH4",
) -> Inventory:
    """Build a point source inventory in kg/y, as CorsoInventory would."""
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


def test_subtract_point_sources_maps_point_to_cell(cams_file: Path) -> None:
    """The point emissions are removed from the right cells and sectors."""
    adjusted = CAMSGlobal(cams_file)
    points = _point_inventory(
        longitudes=[-0.04, -0.04, 1.0],
        latitudes=[-0.04, 0.04, 0.0],
        sectors=["power", "cement", "power"],
        emissions_kg_s=[1.0, 2.0, 4.0],
    )

    adjusted.subtract(
        points,
        category_mapping={"power": "ene", "cement": "res"},
        negative_policy="allow",
    )

    # Only the cells holding a source change, by exactly that source's rate.
    original = adjusted.gdf_original
    ene_removed = (original[("ene", "CH4")] - adjusted.gdf[("ene", "CH4")]).to_numpy()
    res_removed = (original[("res", "CH4")] - adjusted.gdf[("res", "CH4")]).to_numpy()
    expected_ene = np.zeros(4)
    expected_res = np.zeros(4)
    expected_ene[0] = 1.0 * SEC_PER_YR
    expected_res[1] = 2.0 * SEC_PER_YR
    np.testing.assert_allclose(ene_removed, expected_ene, rtol=1e-9)
    np.testing.assert_allclose(res_removed, expected_res, rtol=1e-9)

    # The third source is outside the CAMS domain and is therefore dropped.
    summary = adjusted.subtraction_summary
    assert summary["removed_kg_y"][("ene", "CH4")] == pytest.approx(1.0 * SEC_PER_YR)
    assert summary["clipped_values"] == 0


def test_negative_policy_clip_and_raise(cams_file: Path) -> None:
    excessive = _point_inventory(
        longitudes=[-0.04],
        latitudes=[-0.04],
        sectors=["power"],
        emissions_kg_s=[1e20],
    )

    clipped = CAMSGlobal(cams_file)
    with pytest.warns(RuntimeWarning, match="clipped to"):
        clipped.subtract(excessive, category_mapping={"power": "ene"})
    assert clipped.gdf[("ene", "CH4")].iloc[0] == 0
    assert clipped.subtraction_summary["clipped_cells"] == {("ene", "CH4"): [0]}
    # The summary reports that far less was removed than was requested.
    assert (
        clipped.subtraction_summary["removed_kg_y"][("ene", "CH4")]
        < clipped.subtraction_summary["requested_kg_y"][("ene", "CH4")]
    )

    with pytest.raises(ValueError, match="negative values"):
        CAMSGlobal(cams_file).subtract(
            excessive, category_mapping={"power": "ene"}, negative_policy="raise"
        )


def test_profiles_reproduce_the_monthly_fluxes(cams_file: Path) -> None:
    """gdf + temporal profiles must carry the same information as the input."""
    inventory = CAMSGlobal(cams_file)
    areas = np.asarray(inventory.grid.cell_areas)

    da = get_temporally_scaled_array(
        inventory,
        pd.date_range("2025-01-01", "2026-01-01", freq="MS", inclusive="left"),
        sum_over_cells=False,
    )
    # kg/y per cell back to the kg m-2 s-1 of the CAMS file.
    flux = da / SEC_PER_YR / xr.DataArray(areas, dims="cell")

    for category in ("ene", "res"):
        np.testing.assert_allclose(
            flux.sel(category=category, substance="CH4").transpose("time", "cell"),
            inventory.monthly_flux.sel(category=category),
            rtol=1e-12,
        )


def _species_file(
    tmp_path: Path, species: str, flux: float, molecular_weight: float
) -> Path:
    path = tmp_path / f"CAMS-GLOB-ANT_v6.2_{species}_2025.nc"
    xr.Dataset(
        data_vars={
            "sum": (
                ("time", "lat", "lon"),
                np.full((12, 2, 2), flux, dtype=np.float32),
                {
                    "units": "kg m-2 s-1",
                    "long_name": f"Emissions of {species} for sum of sectors",
                    "molecular_weight": np.float32(molecular_weight),
                    "molecular_weight_units": "g mole-1",
                },
            )
        },
        coords={
            "time": ("time", np.arange(12), {"units": "months since 2025-01-01"}),
            "lat": [-0.05, 0.05],
            "lon": [-0.05, 0.05],
        },
    ).to_netcdf(path)
    return path


def test_lumping_weights_sum_by_moles(tmp_path: Path) -> None:
    from emiproc.inventories.cams_global import read_cams_global

    propene = _species_file(tmp_path, "propene", 42.0, 42.0)
    toluene = _species_file(tmp_path, "toluene", 92.0, 92.0)
    files = [toluene, propene]

    # 1 mol of propene + 0.5 * 1 mol of toluene, expressed as kg of propene.
    expected = (1.0 + 0.5) * 42.0
    by_mapping = read_cams_global(
        files, substance="VOCs", lumping_weights={"propene": 1.0, "toluene": 0.5}
    )
    by_sequence = read_cams_global(files, substance="VOCs", lumping_weights=[0.5, 1])

    for inventory in (by_mapping, by_sequence):
        assert inventory.molecular_weight == 42.0
        np.testing.assert_allclose(inventory.monthly_flux.values, expected)
        np.testing.assert_allclose(
            inventory.gdf[("sum", "VOCs")].to_numpy(),
            expected * SEC_PER_YR * inventory.grid.cell_areas,
        )

    explicit = read_cams_global(
        files,
        substance="VOCs",
        lumping_weights={"propene": 1.0, "toluene": 0.5},
        lumped_molecular_weight=21.0,
    )
    np.testing.assert_allclose(explicit.monthly_flux.values, expected / 2)


def test_lumping_weights_errors(tmp_path: Path) -> None:
    from emiproc.inventories.cams_global import read_cams_global

    files = [
        _species_file(tmp_path, "propene", 1.0, 42.0),
        _species_file(tmp_path, "toluene", 1.0, 92.0),
    ]
    with pytest.raises(ValueError, match="No lumping weight"):
        read_cams_global(files, substance="VOCs", lumping_weights={"propene": 1.0})
    with pytest.raises(ValueError, match="lumping weights for 2 files"):
        read_cams_global(files, substance="VOCs", lumping_weights=[1.0])
    with pytest.raises(ValueError, match="lumped_molecular_weight"):
        read_cams_global(files, substance="VOCs", lumping_weights=[0.5, 0.5])


def _sector_file(
    tmp_path: Path,
    species: str,
    sectors: dict[str, float],
    long_name_species: str = "CO2",
    latitudes: list[float] | None = None,
    longitudes: list[float] | None = None,
    molecular_weight: float | None = None,
) -> Path:
    """A monthly CAMS file with constant sector fluxes and a ``sum``."""
    latitudes = [-0.05, 0.05] if latitudes is None else latitudes
    longitudes = [-0.05, 0.05] if longitudes is None else longitudes
    shape = (12, len(latitudes), len(longitudes))

    def variable(value: float, sector: str) -> tuple:
        return (
            ("time", "lat", "lon"),
            np.full(shape, value, dtype=np.float32),
            {
                "units": "kg m-2 s-1",
                "sector_name": sector,
                "long_name": f"Emissions of {long_name_species} for {sector} sector",
                **(
                    {}
                    if molecular_weight is None
                    else {
                        "molecular_weight": np.float32(molecular_weight),
                        "molecular_weight_units": "g mole-1",
                    }
                ),
            },
        )

    path = tmp_path / f"CAMS-GLOB-ANT_v6.2_{species}_2025.nc"
    data_vars = {sector: variable(value, sector) for sector, value in sectors.items()}
    data_vars["sum"] = variable(sum(sectors.values()), "sum")
    xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": ("time", np.arange(12), {"units": "months since 2025-01-01"}),
            "lat": latitudes,
            "lon": longitudes,
        },
    ).to_netcdf(path)
    return path


def _single_variable_file(
    path: Path,
    value: float,
    variable: str,
    long_name: str,
    latitudes: list[float] | None = None,
    longitudes: list[float] | None = None,
) -> Path:
    """A monthly file with one variable and no sector attribute (ex. BIO)."""
    latitudes = [-0.05, 0.05] if latitudes is None else latitudes
    longitudes = [-0.05, 0.05] if longitudes is None else longitudes
    xr.Dataset(
        data_vars={
            variable: (
                ("time", "lat", "lon"),
                np.full((12, len(latitudes), len(longitudes)), value),
                {"units": "kg m-2 s-1", "long_name": long_name},
            )
        },
        coords={
            "time": ("time", np.arange(12), {"units": "months since 2025-01-01"}),
            "lat": latitudes,
            "lon": longitudes,
        },
    ).to_netcdf(path)
    return path


def _daily_file(
    path: Path,
    variable: str = "shipping",
    latitudes: list[float] | None = None,
    long_name: str = "CH4 emissions (daily mean)",
) -> Path:
    """A daily file whose flux equals the zero based day of the year."""
    latitudes = [-0.05, 0.05] if latitudes is None else latitudes
    longitudes = [-0.05, 0.05] if len(latitudes) == 2 else [-1.0, 0.0, 1.0]
    values = np.broadcast_to(
        np.arange(365, dtype=np.float64)[:, None, None],
        (365, len(latitudes), len(longitudes)),
    ).copy()
    xr.Dataset(
        data_vars={
            variable: (
                ("time", "lat", "lon"),
                values,
                {"units": "kg m-2 s-1", "long_name": long_name},
            )
        },
        coords={
            "time": ("time", np.arange(365), {"units": "days since 2025-01-01 00:00"}),
            "lat": latitudes,
            "lon": longitudes,
        },
    ).to_netcdf(path)
    return path


def test_summing_files_keeps_the_union_of_the_sectors(tmp_path: Path) -> None:
    """Like co2-excl-short + co2-short-cycle, which have different sectors."""
    excl_short = _sector_file(
        tmp_path, "co2-excl-short", {"ene": 1.0, "ind": 2.0}, "CO2_ex_s_c"
    )
    short_cycle = _sector_file(
        tmp_path, "co2-short-cycle", {"ene": 0.5, "awb": 4.0}, "CO2_s_c"
    )

    inv = read_cams_global([excl_short, short_cycle])

    assert inv.substance_name == "CO2"
    assert list(inv.monthly_flux["category"].values) == ["ene", "ind", "awb"]
    np.testing.assert_allclose(inv.monthly_flux.sel(category="ene"), 1.5)
    np.testing.assert_allclose(inv.monthly_flux.sel(category="ind"), 2.0)
    np.testing.assert_allclose(inv.monthly_flux.sel(category="awb"), 4.0)
    # Mass is conserved: the gdf holds the sum of all sectors of both files.
    areas = np.asarray(inv.grid.cell_areas)
    total = sum(inv.gdf[(cat, "CO2")].to_numpy() for cat in ["ene", "ind", "awb"])
    np.testing.assert_allclose(total, 7.5 * SEC_PER_YR * areas, rtol=1e-6)
    assert inv.molecular_weight is None


def test_summed_co2_files_allow_a_sector_mapped_subtraction(tmp_path: Path) -> None:
    from emiproc.inventories.corso import CORSO_TO_CAMS_CATEGORIES

    inv = read_cams_global(
        [
            _sector_file(tmp_path, "co2-excl-short", {"ene": 1.0, "ind": 2.0}),
            _sector_file(tmp_path, "co2-short-cycle", {"ene": 0.5}),
        ]
    )
    cell_kg_y = float(inv.gdf[("ene", "CO2")].iloc[0])
    points = _point_inventory(
        longitudes=[-0.04],
        latitudes=[-0.04],
        sectors=["power"],
        emissions_kg_s=[1.0],
        substance="CO2",
    )

    inv.subtract(points, category_mapping=CORSO_TO_CAMS_CATEGORIES)

    assert inv.gdf[("ene", "CO2")].iloc[0] == pytest.approx(cell_kg_y - SEC_PER_YR)
    # Only the mapped sector changes.
    pd.testing.assert_series_equal(
        inv.gdf[("ind", "CO2")], inv.gdf_original[("ind", "CO2")]
    )


@pytest.mark.parametrize(
    "ant_label, ship_label, canonical",
    [("CO2_s_c", "Carbon dioxide", "CO2"), ("CO", "Carbon monoxide", "CO")],
)
def test_ant_and_ship_labels_of_the_same_substance_are_summed(
    tmp_path: Path, ant_label: str, ship_label: str, canonical: str
) -> None:
    ant = _sector_file(tmp_path, "ant", {"ene": 2.0}, ant_label)
    ship = _daily_file(
        tmp_path / "CAMS-GLOB-SHIP_v3.2_ship_2025.nc",
        long_name=f"{ship_label} emissions (daily mean)",
    )

    inv = read_cams_global([ant, ship], date=datetime(2025, 1, 2))

    assert inv.substance_name == canonical
    np.testing.assert_allclose(inv.monthly_flux.sel(category="shipping"), 1.0)


def test_summing_different_substances_requires_a_substance(tmp_path: Path) -> None:
    co2 = _sector_file(tmp_path, "co2-excl-short", {"ene": 1.0}, "CO2")
    co = _sector_file(tmp_path, "carbon-monoxide", {"ene": 1.0}, "CO")

    with pytest.raises(ValueError, match="different substances"):
        read_cams_global([co2, co])
    assert read_cams_global([co2, co], substance="CO2+CO").substance_name == "CO2+CO"


def test_files_on_different_grids_are_remapped_before_summation(
    tmp_path: Path,
) -> None:
    anthropogenic = _sector_file(tmp_path, "isoprene", {"res": 2.0}, "isoprene")
    # CAMS-GLOB-BIO: a single variable on a coarser grid.
    biogenic = _single_variable_file(
        tmp_path / "CAMS-GLOB-BIO_v4.0_isoprene_2025.nc",
        value=4.0,
        variable="emiss_bio",
        long_name="isoprene        ",
        latitudes=[-0.125, 0.125],
        longitudes=[-0.125, 0.125],
    )

    inv = read_cams_global([biogenic, anthropogenic], substance="VOCs")

    # The result is on the finest grid, the 0.1 degree one.
    assert inv.grid.dx == pytest.approx(0.1)
    assert sorted(inv.monthly_flux["category"].values) == ["emiss_bio", "res"]
    np.testing.assert_allclose(inv.monthly_flux.sel(category="res"), 2.0)
    np.testing.assert_allclose(
        inv.monthly_flux.sel(category="emiss_bio"), 4.0, rtol=1e-4
    )
    assert any("remapped" in entry for entry in inv.history)


def test_variables_only_for_a_single_file(tmp_path: Path) -> None:
    files = [
        _sector_file(tmp_path, "co2-excl-short", {"ene": 1.0}),
        _sector_file(tmp_path, "co2-short-cycle", {"ene": 1.0}),
    ]
    with pytest.raises(ValueError, match="only be given for a single file"):
        read_cams_global(files, variables=["ene"])


def test_date_selects_monthly_and_daily_values_before_summation(
    cams_file: Path, tmp_path: Path
) -> None:
    shipping = _daily_file(tmp_path / "CAMS-GLOB-SHIP_v3.2_methane_2025.nc")
    requested_date = datetime(2025, 2, 10, 12, 30)

    inv = read_cams_global([cams_file, shipping], date=requested_date)

    assert inv.monthly_flux.sizes["time"] == 1
    assert pd.Timestamp(inv.monthly_flux["time"].values[0]) == requested_date
    # February: ene 2 and res 4; February 10 is the zero based day 40.
    np.testing.assert_allclose(inv.monthly_flux.sel(category="ene"), 2.0)
    np.testing.assert_allclose(inv.monthly_flux.sel(category="res"), 4.0)
    np.testing.assert_allclose(inv.monthly_flux.sel(category="shipping"), 40.0)
    assert inv.t_profiles_groups is None


def test_daily_inventory_requires_an_available_date(tmp_path: Path) -> None:
    shipping = _daily_file(tmp_path / "CAMS-GLOB-SHIP_v3.2_methane_2025.nc")

    with pytest.raises(ValueError, match="Pass a datetime with `date=`"):
        CAMSGlobal(shipping)
    with pytest.raises(ValueError, match="is not available"):
        CAMSGlobal(shipping, date=datetime(2026, 1, 1))


def test_daily_irregular_latitudes_give_a_rectilinear_grid(tmp_path: Path) -> None:
    from emiproc.grids import RectilinearGrid

    ocean = _daily_file(
        tmp_path / "CAMS-GLOB-OCE_v4.1_methane_2025.nc",
        variable="emi_oceans",
        latitudes=[-0.8, 0.0, 1.2],
    )

    inv = CAMSGlobal(ocean, date=datetime(2025, 1, 6))

    assert isinstance(inv.grid, RectilinearGrid)
    np.testing.assert_allclose(inv.monthly_flux, 5.0)


def test_emission_selection_ignores_ancillary_data_fields(tmp_path: Path) -> None:
    source = _single_variable_file(
        tmp_path / "source.nc", 2.0, "custom", "Emissions of CH4 for custom sector"
    )
    with xr.open_dataset(source, decode_times=False) as dataset:
        with_ancillary = dataset.load().assign(
            quality_flag=("time", np.zeros(12, dtype=np.int8))
        )
    path = tmp_path / "source_with_quality_flag.nc"
    with_ancillary.to_netcdf(path)

    inv = read_cams_global([path])

    assert list(inv.monthly_flux["category"].values) == ["custom"]
    np.testing.assert_allclose(inv.monthly_flux, 2.0)


def test_molecular_weight_changes_the_mass_basis(tmp_path: Path, caplog) -> None:
    """CAMS-GLOB-ANT gives NOx as NO, CORSO as NO2."""
    # 30 kg of NO are 1 kmol, i.e. 46 kg of NO2.
    ant = _sector_file(
        tmp_path,
        "nitrogen-oxides",
        {"ene": 30.0, "ind": 60.0},
        "NOx",
        molecular_weight=30,
    )
    ship = _daily_file(
        tmp_path / "CAMS-GLOB-SHIP_v3.2_nitrogen-oxides_2025.nc",
        long_name="NOx emissions",
    )

    with caplog.at_level("WARNING"):
        inv = read_cams_global(
            [ant, ship], date=datetime(2025, 1, 6), molecular_weight=46.0
        )

    assert inv.molecular_weight == 46.0
    np.testing.assert_allclose(inv.monthly_flux.sel(category="ene"), 46.0)
    np.testing.assert_allclose(inv.monthly_flux.sel(category="ind"), 92.0)
    # The shipping file states no molar mass: it is kept and reported.
    np.testing.assert_allclose(inv.monthly_flux.sel(category="shipping"), 5.0)
    assert "CAMS-GLOB-SHIP_v3.2_nitrogen-oxides_2025.nc has no" in caplog.text
    assert any("46 g/mol" in entry for entry in inv.history)
    areas = np.asarray(inv.grid.cell_areas)
    np.testing.assert_allclose(
        inv.gdf[("ene", "NOx")].to_numpy(), 46.0 * SEC_PER_YR * areas, rtol=1e-6
    )

    # A single file is converted as well, and keeps its sectors.
    single = read_cams_global(ant, molecular_weight=46.0)
    assert single.molecular_weight == 46.0
    assert list(single.monthly_flux["category"].values) == ["ene", "ind"]
    np.testing.assert_allclose(single.monthly_flux.sel(category="ene"), 46.0)

    # Without the conversion the file is unchanged and states its own basis.
    unchanged = read_cams_global([ant, ship], date=datetime(2025, 1, 6))
    assert unchanged.molecular_weight == 30.0
    np.testing.assert_allclose(unchanged.monthly_flux.sel(category="ene"), 30.0)

    with pytest.raises(ValueError, match="cannot be combined"):
        read_cams_global([ant], molecular_weight=46.0, lumping_weights=[1.0])


def test_summed_files_keep_the_molecular_weight_they_agree_on(tmp_path: Path) -> None:
    co2 = _sector_file(tmp_path, "co2-excl-short", {"ene": 1.0}, molecular_weight=44)
    short = _sector_file(tmp_path, "co2-short-cycle", {"ene": 1.0}, molecular_weight=44)
    co = _sector_file(
        tmp_path, "carbon-monoxide", {"ene": 1.0}, "CO", molecular_weight=28
    )
    no_attribute = _sector_file(tmp_path, "other", {"ene": 1.0})

    assert read_cams_global([co2, short, no_attribute]).molecular_weight == 44.0
    assert read_cams_global([co2, co], substance="X").molecular_weight is None
