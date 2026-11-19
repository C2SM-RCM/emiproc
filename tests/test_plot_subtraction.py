"""Tests for the plots of :py:meth:`emiproc.inventories.Inventory.subtract`."""

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest
from matplotlib.collections import LineCollection
from shapely.geometry import Point

from emiproc.grids import RegularGrid, WGS84
from emiproc.inventories import Inventory
from emiproc.plots import plot_emission_field, plot_subtraction


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture
def reduced() -> tuple[Inventory, Inventory]:
    """A 3x3 inventory with a point removed in cell 0 and one clipped in cell 8."""
    grid = RegularGrid(xmin=0, ymin=0, xmax=3, ymax=3, nx=3, ny=3, name="g", crs=WGS84)
    inv = Inventory.from_gdf(
        gpd.GeoDataFrame(
            {("ene", "CO2"): [100.0] * 9, ("ind", "CO2"): [10.0] * 9},
            geometry=grid.gdf.geometry,
            crs=WGS84,
        ),
        name="gridded",
    )
    inv.grid = grid
    points = Inventory()
    points.name = "points"
    points.gdf = None
    points.gdfs = {
        "ene": gpd.GeoDataFrame(
            {"CO2": [50.0, 500.0]},
            geometry=[Point(0.5, 0.5), Point(2.5, 2.5)],
            crs=WGS84,
        )
    }
    with pytest.warns(RuntimeWarning, match="clipped"):
        inv.subtract(points)
    return inv, points


def _outlined_cells(ax) -> dict[str, int]:
    """Number of outlined cells per legend label."""
    return {
        collection.get_label(): len(collection.get_paths())
        for collection in ax.collections
        if isinstance(collection, LineCollection)
    }


@pytest.mark.parametrize("field", ["current", "original", "difference"])
def test_plot_emission_field(reduced, field: str) -> None:
    inv, _ = reduced
    ax = plot_emission_field(inv, "CO2", field=field)
    assert "CO2" in ax.get_title()


def test_plot_emission_field_per_category_and_unit(reduced) -> None:
    inv, _ = reduced
    ax = plot_emission_field(inv, "CO2", category="ind", per_area=False)
    assert "ind" in ax.get_title()
    with pytest.raises(ValueError, match="No emissions"):
        plot_emission_field(inv, "NOx")
    with pytest.raises(ValueError, match="field="):
        plot_emission_field(inv, "CO2", field="nope")


@pytest.mark.parametrize("difference, n_axes", [(False, 2), (True, 3)])
def test_plot_subtraction_panels(reduced, difference: bool, n_axes: int) -> None:
    inv, points = reduced
    fig, axes = plot_subtraction(
        inv, "CO2", difference=difference, point_sources=points
    )
    assert len(axes) == n_axes
    # The point sources are drawn on every panel.
    for ax in axes:
        assert "point sources" in ax.get_legend_handles_labels()[1]


def test_mark_cells(reduced) -> None:
    inv, _ = reduced

    ax = plot_emission_field(inv, "CO2", mark_cells="removed")
    assert _outlined_cells(ax) == {"removed cells": 2}

    ax = plot_emission_field(inv, "CO2", mark_cells="clipped")
    assert _outlined_cells(ax) == {"removed cells": 2, "clipped cells": 1}

    # Only the clipped cells of the plotted category are marked.
    ax = plot_emission_field(inv, "CO2", category="ind", mark_cells="clipped")
    assert _outlined_cells(ax) == {}

    with pytest.raises(ValueError, match="mark_cells"):
        plot_emission_field(inv, "CO2", mark_cells="nope")


def test_plot_subtraction_requires_a_subtraction(reduced) -> None:
    inv, _ = reduced
    plain = Inventory.from_gdf(inv.gdf.copy(), name="plain")
    plain.grid = inv.grid
    with pytest.raises(ValueError, match="Call `inv.subtract"):
        plot_subtraction(plain, "CO2")
    with pytest.raises(ValueError, match="Call `inv.subtract"):
        plot_emission_field(plain, "CO2", field="original")


def test_before_and_after_share_the_color_scale() -> None:
    grid = RegularGrid(xmin=0, ymin=0, xmax=2, ymax=1, nx=2, ny=1, name="g", crs=WGS84)
    inv = Inventory.from_gdf(
        gpd.GeoDataFrame(
            {("ene", "CO2"): [100.0, 40.0]}, geometry=grid.gdf.geometry, crs=WGS84
        ),
        name="gridded",
    )
    inv.grid = grid
    points = Inventory()
    points.name = "points"
    points.gdf = None
    points.gdfs = {
        "ene": gpd.GeoDataFrame({"CO2": [60.0]}, geometry=[Point(0.5, 0.5)], crs=WGS84)
    }
    inv.subtract(points)

    fig, axes = plot_subtraction(inv, "CO2", per_area=False)

    # After the subtraction both cells hold 40, but the after panel keeps the
    # scale of the before panel instead of rescaling to its own maximum.
    before, after = (ax.collections[0].get_clim() for ax in axes)
    assert before == after == pytest.approx((40.0, 100.0))
