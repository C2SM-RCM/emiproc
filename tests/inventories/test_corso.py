from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from emiproc.inventories.corso import CorsoEmissions, interp_monthly_values
from emiproc.utilities import SEC_PER_YR


@pytest.fixture
def corso_directory(tmp_path: Path) -> Path:
    def write_profile(filename: str, values: np.ndarray) -> None:
        columns = [f"value_{index}" for index in range(values.size)] + ["unused"]
        table = pd.DataFrame(
            [np.append(values, np.nan)],
            index=pd.Index([1], name="ID"),
            columns=columns,
        )
        table.to_csv(tmp_path / filename, sep=";")

    write_profile("corso_ps_hourly_profiles_v2.0.csv", np.ones(24))
    write_profile("corso_ps_weekly_profiles_v2.0.csv", np.ones(7))
    write_profile("corso_ps_monthly_profiles_v2.0.csv", np.ones(12))
    write_profile("corso_ps_vertical_profiles_v2.0.csv", np.arange(16))

    one_kg_s_in_kty = SEC_PER_YR / 1_000_000
    catalogue = pd.DataFrame(
        {
            "plant_name": ["nearby", "nearby", "separate"],
            "longitude": [8.0000, 8.0010, 9.0],
            "latitude": [47.0000, 47.0010, 48.0],
            "sector": ["power", "power", "cement"],
            "fuel": ["coal", "coal", "other"],
            "ID_MonthFact": [1, 1, 1],
            "ID_WeekFact": [1, 1, 1],
            "ID_HourFact": [1, 1, 1],
            "ID_VertProf": [1, 1, 1],
            "co2_kty": one_kg_s_in_kty * np.array([1.0, 2.0, 4.0]),
        },
        index=pd.Index([1, 2, 3], name="ID"),
    )
    catalogue.to_csv(tmp_path / "corso_ps_catalogue_v2.0.csv", sep=";")
    return tmp_path


def test_corso_public_api_and_profiles(corso_directory: Path) -> None:
    corso = CorsoEmissions(corso_directory)
    requested_date = datetime(2021, 1, 4, 0)

    assert corso.get_dataset().sizes == {"ID": 3}
    assert corso.get_emission(1, "co2", requested_date) == pytest.approx(1.0)
    np.testing.assert_allclose(
        corso.get_emission_tser(2, "co2", [requested_date, requested_date]),
        [2.0, 2.0],
    )
    heights, profile = corso.get_profile(1)
    np.testing.assert_array_equal(heights, np.arange(0, 1501, 100))
    np.testing.assert_array_equal(profile, np.arange(16))
    assert interp_monthly_values(np.ones(12), requested_date) == 1.0


def test_corso_filter_preserves_open_bounds(corso_directory: Path) -> None:
    corso = CorsoEmissions(corso_directory)
    corso.filter_emissions(8.0, 8.01, 47.0, 47.01)

    assert corso.df_emiss.index.tolist() == [2]


def test_corso_netcdf_export_and_source_grouping(
    corso_directory: Path, tmp_path: Path
) -> None:
    corso = CorsoEmissions(corso_directory)
    dataset = corso.save_sources_to_netcdf(
        tmp_path / "corso.nc",
        sum_nearby_same_name=True,
        distance_threshold_m=1_000,
    )

    assert dataset.sizes["source"] == 2
    assert dataset["co2"].attrs["units"] == "kg s-1"
    np.testing.assert_allclose(np.sort(dataset["co2"]), [3.0, 4.0])
    assert (tmp_path / "corso.nc").is_file()


def test_corso_inventory_is_a_regular_inventory(corso_directory: Path) -> None:
    """The CORSO database is usable like any other emiproc inventory."""
    from emiproc.inventories import Inventory
    from emiproc.inventories.corso import CorsoInventory
    from emiproc.inventories.utils import get_total_emissions

    inv = CorsoInventory(corso_directory)

    assert isinstance(inv, Inventory)
    assert sorted(inv.categories) == ["cement", "power"]
    assert inv.substances == ["CO2"]
    # Point sources live in `gdfs`, not on a grid.
    assert inv.gdf is None
    assert all(geom.geom_type == "Point" for geom in inv.gdfs["power"].geometry)

    # The catalogue holds 1 + 2 + 4 kg/s, converted to kg/y.
    totals = get_total_emissions(inv)
    assert totals["CO2"]["__total__"] == pytest.approx(7.0 * SEC_PER_YR)
    assert totals["CO2"]["power"] == pytest.approx(3.0 * SEC_PER_YR)
    assert totals["CO2"]["cement"] == pytest.approx(4.0 * SEC_PER_YR)


def test_corso_inventory_sets_profiles(corso_directory: Path) -> None:
    from emiproc.inventories.corso import CorsoInventory
    from emiproc.profiles.temporal.profiles import (
        DailyProfile,
        MounthsProfile,
        WeeklyProfile,
    )

    inv = CorsoInventory(corso_directory)

    assert inv.t_profiles_groups is not None
    assert set(inv.t_profiles_groups.types) == {
        DailyProfile,
        WeeklyProfile,
        MounthsProfile,
    }
    assert inv.t_profiles_indexes.dims == ("category", "substance")

    assert inv.v_profiles is not None
    # Ratios are normalised and the heights are the tops of the layers.
    np.testing.assert_allclose(inv.v_profiles.ratios.sum(axis=1), 1.0)
    assert inv.v_profiles.height[0] == pytest.approx(100.0)
    assert len(inv.v_profiles.height) == inv.v_profiles.ratios.shape[1]


def test_corso_inventory_mapping_and_filtering(corso_directory: Path) -> None:
    from emiproc.inventories.corso import CorsoInventory
    from emiproc.inventories.utils import get_total_emissions

    mapped = CorsoInventory(
        corso_directory,
        categories_mapping={"power": "ene", "cement": "ind"},
        substances=["CO2"],
    )
    assert sorted(mapped.categories) == ["ene", "ind"]

    # Only the two sources around (8.0, 47.0) are inside the
    # (west, south, east, north) box.
    cropped = CorsoInventory(corso_directory, bbox=(7.5, 46.5, 8.5, 47.5))
    assert get_total_emissions(cropped)["CO2"]["__total__"] == pytest.approx(
        3.0 * SEC_PER_YR
    )

    with pytest.raises(ValueError, match="not in the CORSO catalogue"):
        CorsoInventory(corso_directory, substances=["CH4"])


def test_corso_to_cams_mappings() -> None:
    from emiproc.inventories.corso import (
        CORSO_TO_CAMS_CATEGORIES,
        CORSO_TO_CAMS_SUBSTANCES,
    )

    assert CORSO_TO_CAMS_CATEGORIES["power"] == "ene"
    assert CORSO_TO_CAMS_CATEGORIES["iron&steel"] == "ind"
    assert CORSO_TO_CAMS_SUBSTANCES == {"NOX": "NOx", "SOX": "SO2"}


def test_corso_inventory_can_be_subtracted_from_a_gridded_inventory(
    corso_directory: Path,
) -> None:
    """The end to end double counting workflow."""
    import geopandas as gpd

    from emiproc.grids import RegularGrid, WGS84
    from emiproc.inventories import Inventory
    from emiproc.inventories.corso import CorsoInventory

    points = CorsoInventory(corso_directory, bbox=(7.5, 46.5, 8.5, 47.5))

    grid = RegularGrid(
        xmin=7.5, ymin=46.5, xmax=8.5, ymax=47.5, nx=2, ny=2, name="coarse", crs=WGS84
    )
    coarse = Inventory.from_gdf(
        gpd.GeoDataFrame(
            {("ene", "CO2"): np.full(4, 10.0 * SEC_PER_YR)},
            geometry=grid.gdf.geometry,
            crs=WGS84,
        ),
        name="coarse",
    )
    coarse.grid = grid

    coarse.subtract(points, category_mapping={"power": "ene"})

    # The cell holding the two sources lost exactly their emissions.
    assert coarse.gdf[("ene", "CO2")].sum() == pytest.approx(37.0 * SEC_PER_YR)
    assert coarse.gdf_original[("ene", "CO2")].sum() == pytest.approx(40.0 * SEC_PER_YR)


def test_corso_inventory_is_a_point_source_inventory(corso_directory: Path) -> None:
    from emiproc.inventories.corso import CorsoInventory
    from emiproc.inventories.point_sources import PointSourceInventory

    inv = CorsoInventory(corso_directory)

    assert isinstance(inv, PointSourceInventory)
    assert inv.sources.index.tolist() == [1, 2, 3]
    assert inv.sources.loc[3, "name"] == "separate"
    assert inv.sources.loc[1, "fuel"] == "coal"
    assert inv.sources.loc[1, "sector"] == "power"
    assert inv.gdfs["power"].index.tolist() == [1, 2]
    assert inv.select("nearby") == [1, 2]


def test_corso_scaling_reaches_the_time_series(corso_directory: Path) -> None:
    from emiproc.inventories.corso import CorsoInventory

    inv = CorsoInventory(corso_directory)
    requested_date = datetime(2021, 1, 4, 0)

    # 1 + 2 kg/s of the plant "nearby" observed as 1.5 kg/s.
    factor = inv.scale_plant("nearby", observed=1.5 * SEC_PER_YR / 1e3)

    assert factor == pytest.approx(0.5)
    assert inv.get_emission(1, "co2", requested_date) == pytest.approx(0.5)
    np.testing.assert_allclose(
        inv.get_emission_tser(2, "co2", [requested_date, requested_date]), [1.0, 1.0]
    )
    assert inv.get_emission(3, "co2", requested_date) == pytest.approx(4.0)
    # The reader keeps the catalogue values.
    assert inv.reader.get_emission(1, "co2", requested_date) == pytest.approx(1.0)
    assert inv.unscaled().get_emission(1, "co2", requested_date) == pytest.approx(1.0)
    heights, profile = inv.get_profile(1)
    np.testing.assert_array_equal(profile, np.arange(16))


def test_corso_profiles_are_rebuilt_with_the_scaled_weights(tmp_path: Path) -> None:
    from emiproc.inventories.corso import CorsoInventory

    def write_profile(filename: str, rows: dict[int, np.ndarray]) -> None:
        size = len(next(iter(rows.values())))
        columns = [f"value_{index}" for index in range(size)] + ["unused"]
        pd.DataFrame(
            [np.append(values, np.nan) for values in rows.values()],
            index=pd.Index(list(rows), name="ID"),
            columns=columns,
        ).to_csv(tmp_path / filename, sep=";")

    write_profile("corso_ps_hourly_profiles_v2.0.csv", {1: np.ones(24)})
    write_profile("corso_ps_weekly_profiles_v2.0.csv", {1: np.ones(7)})
    write_profile("corso_ps_monthly_profiles_v2.0.csv", {1: np.ones(12)})
    # Two plants with all their emissions in different layers.
    write_profile(
        "corso_ps_vertical_profiles_v2.0.csv",
        {1: np.eye(16)[0], 2: np.eye(16)[1]},
    )
    pd.DataFrame(
        {
            "plant_name": ["low", "high"],
            "longitude": [8.0, 9.0],
            "latitude": [47.0, 48.0],
            "sector": ["power", "power"],
            "ID_MonthFact": [1, 1],
            "ID_WeekFact": [1, 1],
            "ID_HourFact": [1, 1],
            "ID_VertProf": [1, 2],
            "co2_kty": [1.0, 1.0],
        },
        index=pd.Index([1, 2], name="ID"),
    ).to_csv(tmp_path / "corso_ps_catalogue_v2.0.csv", sep=";")

    inv = CorsoInventory(tmp_path)
    np.testing.assert_allclose(inv.v_profiles.ratios[0, :2], [0.5, 0.5])

    inv.scale_plant("high", factor=3.0)
    np.testing.assert_allclose(inv.v_profiles.ratios[0, :2], [0.25, 0.75])


def test_corso_grouped_sources_use_the_group_factor(corso_directory: Path) -> None:
    from emiproc.inventories.corso import CorsoInventory

    inv = CorsoInventory(
        corso_directory, group_nearby_sources=True, distance_threshold_m=1_000
    )
    requested_date = datetime(2021, 1, 4, 0)

    assert "1,2" in inv.sources.index
    inv.scale_plant("nearby", factor=2.0)

    # The group sums its members, a member alone uses the group factor.
    assert inv.get_emission("1,2", "co2", requested_date) == pytest.approx(6.0)
    assert inv.get_emission(2, "co2", requested_date) == pytest.approx(4.0)
    heights, profile = inv.get_profile("1,2")
    np.testing.assert_allclose(profile, np.arange(16))


@pytest.fixture
def seasonal_corso(tmp_path: Path) -> Path:
    """Two units of one plant with different monthly profiles, and a third source."""

    def write_profiles(filename: str, rows: dict[int, np.ndarray]) -> None:
        size = len(next(iter(rows.values())))
        columns = [f"value_{index}" for index in range(size)] + ["unused"]
        pd.DataFrame(
            [np.append(values, np.nan) for values in rows.values()],
            index=pd.Index(list(rows), name="ID"),
            columns=columns,
        ).to_csv(tmp_path / filename, sep=";")

    winter = np.array([3.0, 3.0, 0, 0, 0, 0, 0, 0, 0, 0, 3.0, 3.0])
    write_profiles("corso_ps_monthly_profiles_v2.0.csv", {1: np.ones(12), 2: winter})
    write_profiles("corso_ps_weekly_profiles_v2.0.csv", {1: np.ones(7)})
    write_profiles("corso_ps_hourly_profiles_v2.0.csv", {1: np.ones(24)})
    write_profiles("corso_ps_vertical_profiles_v2.0.csv", {1: np.eye(16)[0]})
    pd.DataFrame(
        {
            "plant_name": ["plant", "plant", "other"],
            "longitude": [8.0, 8.001, 9.0],
            "latitude": [47.0, 47.001, 48.0],
            "sector": ["power", "power", "cement"],
            "ID_MonthFact": [1, 2, 2],
            "ID_WeekFact": [1, 1, 1],
            "ID_HourFact": [1, 1, 1],
            "ID_VertProf": [1, 1, 1],
            "co2_kty": [10.0, 20.0, 40.0],
        },
        index=pd.Index([1, 2, 3], name="ID"),
    ).to_csv(tmp_path / "corso_ps_catalogue_v2.0.csv", sep=";")
    return tmp_path


def test_for_month_applies_the_monthly_factor_of_each_source(
    seasonal_corso: Path,
) -> None:
    from emiproc.inventories.corso import CorsoInventory

    inv = CorsoInventory(seasonal_corso)
    kt = 1e6  # kg

    january = inv.for_month(1)
    np.testing.assert_allclose(january.gdfs["power"]["CO2"], [10 * kt, 60 * kt])
    np.testing.assert_allclose(january.gdfs["cement"]["CO2"], [120 * kt])
    # A date selects its month, and a flat profile keeps the annual value.
    august = inv.for_month(datetime(2021, 8, 12))
    np.testing.assert_allclose(august.gdfs["power"]["CO2"], [10 * kt, 0.0])

    # The months average to the annual emissions.
    mean = np.mean([inv.for_month(m).gdfs["power"]["CO2"] for m in range(1, 13)], 0)
    np.testing.assert_allclose(mean, inv.gdfs["power"]["CO2"])
    # The same as the mean of the per source time series over that month.
    hours = pd.date_range("2021-01-01", "2021-02-01", freq="h", inclusive="left")
    series = inv.get_emission_tser(2, "co2", hours, interpolate_month=False)
    assert series.mean() * SEC_PER_YR == pytest.approx(60 * kt)

    # The month is applied: no temporal profiles, and no point-source metadata.
    assert january.t_profiles_groups is None
    with pytest.raises(RuntimeError, match="only available on the inventory as read"):
        january.scale_plant("plant", factor=2.0)
    with pytest.raises(ValueError, match="between 1 and 12"):
        inv.for_month(13)


def test_for_month_follows_the_scaling_and_the_grouping(seasonal_corso: Path) -> None:
    from emiproc.inventories.corso import CorsoInventory

    kt = 1e6  # kg
    inv = CorsoInventory(seasonal_corso)
    inv.scale_plant("plant", factor=2.0)
    np.testing.assert_allclose(
        inv.for_month(1).gdfs["power"]["CO2"], [20 * kt, 120 * kt]
    )
    np.testing.assert_allclose(
        inv.unscaled().for_month(1).gdfs["power"]["CO2"], [10 * kt, 60 * kt]
    )

    # A group of sources sums its members, each with its own monthly profile.
    grouped = CorsoInventory(
        seasonal_corso, group_nearby_sources=True, distance_threshold_m=1_000
    )
    assert grouped.gdfs["power"].index.tolist() == ["1,2"]
    np.testing.assert_allclose(grouped.for_month(1).gdfs["power"]["CO2"], [70 * kt])
    np.testing.assert_allclose(grouped.for_month(8).gdfs["power"]["CO2"], [10 * kt])
