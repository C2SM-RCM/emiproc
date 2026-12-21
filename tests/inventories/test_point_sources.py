"""Tests for :py:class:`emiproc.inventories.point_sources.PointSourceInventory`."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from emiproc.grids import RegularGrid, WGS84
from emiproc.inventories import Inventory
from emiproc.inventories.point_sources import PointSourceInventory
from emiproc.inventories.utils import clip_box, crop_with_shape
from emiproc.regrid import remap_inventory
from shapely.geometry import box


class ToyPoints(PointSourceInventory):
    """Two units of plant "Big Plant", one "Small Plant" and one unnamed source."""

    def __init__(self) -> None:
        super().__init__()
        self.name = "toy"
        self.year = 2025
        self.grid = None
        index = pd.Index(["a1", "a2", "b", "c"], name="ID")
        sources = pd.DataFrame(
            {
                "name": ["Big Plant", "Big Plant", "Small Plant", None],
                "category": ["power", "power", "cement", "power"],
                "longitude": [0.5, 0.6, 1.5, 1.5],
                "latitude": [0.5, 0.6, 1.5, 0.5],
                "fuel": ["coal", "coal", "gas", "gas"],
            },
            index=index,
        )
        emissions = pd.DataFrame(
            # kg/y: the CO2 of the big plant is 1000 + 3000 t/y
            {"CO2": [1e6, 3e6, 5e5, 2e5], "NOX": [10.0, 30.0, 5.0, 2.0]},
            index=index,
        )
        self._set_point_sources(sources, emissions, crs=WGS84)


@pytest.fixture
def toy() -> ToyPoints:
    return ToyPoints()


def _co2(inv: Inventory) -> pd.Series:
    return pd.concat([gdf["CO2"] for gdf in inv.gdfs.values()])


def test_ids_are_the_index_and_not_a_substance(toy: ToyPoints) -> None:
    assert sorted(toy.substances) == ["CO2", "NOX"]
    assert sorted(toy.categories) == ["cement", "power"]
    assert toy.gdfs["power"].index.tolist() == ["a1", "a2", "c"]
    assert toy.sources.loc["b", "fuel"] == "gas"
    assert toy.gdf is None


def test_select_by_name_and_id(toy: ToyPoints) -> None:
    assert toy.select("Big Plant") == ["a1", "a2"]
    assert toy.select("  big   PLANT ") == ["a1", "a2"]
    assert toy.select("c") == ["c"]
    assert toy.select(["b", "c"]) == ["b", "c"]

    with pytest.raises(KeyError, match="Did you mean one of \\['Big Plant'"):
        toy.select("Big Plan")
    with pytest.raises(KeyError, match="Unknown source IDs"):
        toy.select(["a1", "zz"])


def test_scale_by_factor(toy: ToyPoints) -> None:
    factor = toy.scale_plant("Big Plant", factor=0.5)

    assert factor == 0.5
    np.testing.assert_allclose(
        _co2(toy)[["a1", "a2", "b", "c"]], [5e5, 1.5e6, 5e5, 2e5]
    )
    np.testing.assert_allclose(toy.gdfs["power"].loc[["a1", "a2"], "NOX"], [5.0, 15.0])


def test_scale_by_factor_per_substance(toy: ToyPoints) -> None:
    toy.scale_plant("Small Plant", factor={"NOX": 2.0})

    assert toy.gdfs["cement"].loc["b", "NOX"] == pytest.approx(10.0)
    assert toy.gdfs["cement"].loc["b", "CO2"] == pytest.approx(5e5)
    with pytest.raises(ValueError, match="Unknown substances"):
        toy.scale_plant("Small Plant", factor={"CH4": 2.0})


def test_scale_to_observation(toy: ToyPoints) -> None:
    factor = toy.scale_plant("Big Plant", observed=2000.0, energy_mwh=2500.0)

    # 4000 t/y in the inventory, 2000 t/y observed.
    assert factor == pytest.approx(0.5)
    assert toy.gdfs["power"].loc[["a1", "a2"], "CO2"].sum() == pytest.approx(2e6)
    # The same factor on all substances keeps their ratios.
    np.testing.assert_allclose(toy.gdfs["power"].loc[["a1", "a2"], "NOX"], [5.0, 15.0])

    record = toy.scaling.set_index("plant").loc["Big Plant"]
    assert record["original_t"] == pytest.approx(4000.0)
    assert record["target_t"] == pytest.approx(2000.0)
    assert record["intensity_t_per_mwh"] == pytest.approx(0.8)
    assert record["ids"] == ["a1", "a2"]


def test_scaling_is_absolute_and_local(toy: ToyPoints) -> None:
    toy.scale_plant("Big Plant", factor=0.5)
    toy.scale_plant("Big Plant", factor=2.0)

    np.testing.assert_allclose(toy.gdfs["power"].loc[["a1", "a2"], "CO2"], [2e6, 6e6])
    # The other sources are untouched.
    assert toy.gdfs["power"].loc["c", "CO2"] == pytest.approx(2e5)
    assert toy.gdfs["cement"].loc["b", "CO2"] == pytest.approx(5e5)
    # One record per plant, the latest one.
    assert toy.scaling["plant"].tolist() == ["Big Plant"]
    assert toy.factor_of("a1", "CO2") == 2.0
    assert toy.factor_of("b", "CO2") == 1.0
    assert toy.factor_of("b", "CH4") == 1.0


def test_scale_arguments_are_validated(toy: ToyPoints) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        toy.scale_plant("Big Plant")
    with pytest.raises(ValueError, match="exactly one"):
        toy.scale_plant("Big Plant", factor=1.0, observed=1.0)
    with pytest.raises(ValueError, match="not in"):
        toy.scale_plant("Big Plant", observed=1.0, substance="CH4")
    with pytest.raises(ValueError, match="negative"):
        toy.scale_plant("Big Plant", factor=-1.0)


def test_unscaled_returns_the_originals_with_metadata(toy: ToyPoints) -> None:
    toy.scale_plant("Big Plant", factor=3.0)

    original = toy.unscaled()

    np.testing.assert_allclose(
        _co2(original)[["a1", "a2", "b", "c"]], [1e6, 3e6, 5e5, 2e5]
    )
    assert original.name == "toy"
    assert original.scaling.empty
    assert original.select("Big Plant") == ["a1", "a2"]
    # The scaled inventory is not changed.
    assert toy.gdfs["power"].loc["a1", "CO2"] == pytest.approx(3e6)


@pytest.mark.parametrize(
    "operator",
    [
        lambda inv: inv.copy(),
        lambda inv: clip_box(inv, 0, 0, 2, 2),
        lambda inv: crop_with_shape(inv, box(0, 0, 2, 2)),
    ],
    ids=["copy", "clip_box", "crop_with_shape"],
)
def test_operator_results_have_no_point_metadata(toy: ToyPoints, operator) -> None:
    derived = operator(toy)

    with pytest.raises(RuntimeError, match="only available on the inventory as read"):
        derived.scale_plant("Big Plant", factor=2.0)
    with pytest.raises(RuntimeError, match="only available on the inventory as read"):
        derived.select("Big Plant")


def test_is_a_regular_inventory_for_remap_and_subtract(toy: ToyPoints) -> None:
    grid = RegularGrid(xmin=0, ymin=0, xmax=2, ymax=2, nx=2, ny=2, name="g", crs=WGS84)
    toy.scale_plant("Big Plant", factor=0.5)

    remapped = remap_inventory(toy, grid)
    total_co2 = remapped.gdf[[("power", "CO2"), ("cement", "CO2")]].to_numpy().sum()
    assert total_co2 == pytest.approx(2e6 + 5e5 + 2e5)

    gridded = Inventory.from_gdf(
        gpd.GeoDataFrame(
            {("power", "CO2"): np.full(4, 1e7)},
            geometry=grid.gdf.geometry,
            crs=WGS84,
        ),
        name="gridded",
    )
    gridded.grid = grid
    gridded.subtract(toy.unscaled())
    # The unscaled big plant (4e6) and the unnamed source (2e5) are removed.
    assert gridded.gdf[("power", "CO2")].sum() == pytest.approx(4e7 - 4.2e6)
