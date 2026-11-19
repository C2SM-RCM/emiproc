"""Tests for :py:meth:`emiproc.inventories.Inventory.subtract`."""

import logging

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from emiproc.grids import RegularGrid, WGS84
from emiproc.inventories import Inventory

ORIGINAL_ENE = [100.0, 200.0, 300.0, 400.0]
ORIGINAL_IND = [10.0, 20.0, 30.0, 40.0]


@pytest.fixture
def grid() -> RegularGrid:
    return RegularGrid(xmin=0, ymin=0, xmax=2, ymax=2, nx=2, ny=2, name="g", crs=WGS84)


@pytest.fixture
def gridded(grid: RegularGrid) -> Inventory:
    inv = Inventory.from_gdf(
        gpd.GeoDataFrame(
            {("ene", "CO2"): ORIGINAL_ENE, ("ind", "CO2"): ORIGINAL_IND},
            geometry=grid.gdf.geometry,
            crs=WGS84,
        ),
        name="gridded",
    )
    inv.grid = grid
    inv.year = 2025
    return inv


def _points(
    values: list[float], category: str = "power", substance: str = "co2"
) -> Inventory:
    """Points in the cells 0 (lower left) and 3 (upper right) of the grid."""
    inv = Inventory()
    inv.name = "points"
    inv.year = 2025
    inv.gdf = None
    inv.gdfs = {
        category: gpd.GeoDataFrame(
            {substance: values},
            geometry=[Point(0.5, 0.5), Point(1.5, 1.5)][: len(values)],
            crs=WGS84,
        )
    }
    return inv


MAPPINGS = dict(category_mapping={"power": "ene"}, substance_mapping={"co2": "CO2"})


def test_subtract_removes_the_points_from_the_right_cells(gridded: Inventory) -> None:
    gridded.subtract(_points([50.0, 25.0]), **MAPPINGS)

    np.testing.assert_allclose(
        gridded.gdf[("ene", "CO2")].to_numpy(), [50.0, 200.0, 300.0, 375.0]
    )
    # The untouched category keeps its emissions.
    np.testing.assert_allclose(gridded.gdf[("ind", "CO2")].to_numpy(), ORIGINAL_IND)
    summary = gridded.subtraction_summary
    assert summary["removed_kg_y"][("ene", "CO2")] == pytest.approx(75.0)
    assert summary["requested_kg_y"][("ene", "CO2")] == pytest.approx(75.0)
    assert summary["clipped_values"] == 0
    assert summary["clipped_cells"] == {}
    assert "Subtracted" in gridded.history[-1]


def test_original_field_is_kept_and_not_overwritten(gridded: Inventory) -> None:
    gridded.subtract(_points([50.0, 25.0]), **MAPPINGS)
    gridded.subtract(_points([10.0]), **MAPPINGS)

    # The second subtraction is applied on top of the first one ...
    np.testing.assert_allclose(
        gridded.gdf[("ene", "CO2")].to_numpy(), [40.0, 200.0, 300.0, 375.0]
    )
    # ... but the original field is the one before any subtraction.
    np.testing.assert_allclose(
        gridded.gdf_original[("ene", "CO2")].to_numpy(), ORIGINAL_ENE
    )


def test_mass_removed_equals_the_points_inside_the_grid(gridded: Inventory) -> None:
    points = _points([50.0, 25.0])
    # A third point outside of the grid cannot be double counted.
    points.gdfs["power"] = gpd.GeoDataFrame(
        {"co2": [50.0, 25.0, 1000.0]},
        geometry=[Point(0.5, 0.5), Point(1.5, 1.5), Point(5.0, 5.0)],
        crs=WGS84,
    )
    before = gridded.gdf[("ene", "CO2")].sum()

    gridded.subtract(points, **MAPPINGS)

    assert before - gridded.gdf[("ene", "CO2")].sum() == pytest.approx(75.0)


@pytest.mark.parametrize("policy, expected", [("clip", 0.0), ("allow", -400.0)])
def test_negative_policies(gridded: Inventory, policy: str, expected: float) -> None:
    if policy == "clip":
        with pytest.warns(RuntimeWarning, match="clipped to"):
            gridded.subtract(_points([500.0]), negative_policy=policy, **MAPPINGS)
    else:
        gridded.subtract(_points([500.0]), negative_policy=policy, **MAPPINGS)
    assert gridded.gdf[("ene", "CO2")].iloc[0] == pytest.approx(expected)


def test_negative_policy_raise_leaves_the_inventory_unchanged(
    gridded: Inventory,
) -> None:
    points = _points([50.0])
    # A valid column (power -> ene) and one that goes negative (cement -> ind).
    points.gdfs["cement"] = _points([500.0], category="cement").gdfs["cement"]
    with pytest.raises(ValueError, match="negative values"):
        gridded.subtract(
            points,
            category_mapping={"power": "ene", "cement": "ind"},
            substance_mapping={"co2": "CO2"},
            negative_policy="raise",
        )
    np.testing.assert_allclose(gridded.gdf[("ene", "CO2")].to_numpy(), ORIGINAL_ENE)
    np.testing.assert_allclose(gridded.gdf[("ind", "CO2")].to_numpy(), ORIGINAL_IND)
    assert not hasattr(gridded, "gdf_original")


def test_clipping_reports_the_clipped_cells(gridded: Inventory) -> None:
    with pytest.warns(RuntimeWarning):
        gridded.subtract(_points([500.0, 25.0]), **MAPPINGS)

    summary = gridded.subtraction_summary
    assert summary["clipped_cells"] == {("ene", "CO2"): [0]}
    assert summary["clipped_values"] == 1
    assert summary["requested_kg_y"][("ene", "CO2")] == pytest.approx(525.0)
    assert summary["removed_kg_y"][("ene", "CO2")] == pytest.approx(125.0)


def test_missing_categories_are_reported(gridded: Inventory, caplog) -> None:
    with caplog.at_level(logging.WARNING):
        with pytest.warns(RuntimeWarning, match="Nothing was subtracted"):
            gridded.subtract(
                _points([1.0], category="absent"), substance_mapping={"co2": "CO2"}
            )
    assert gridded.subtraction_summary["missing_columns"] == [("absent", "co2")]
    assert "no matching category" in caplog.text
    np.testing.assert_allclose(gridded.gdf[("ene", "CO2")].to_numpy(), ORIGINAL_ENE)

    with pytest.raises(ValueError, match="no matching category"):
        gridded.subtract(
            _points([1.0], category="absent"),
            substance_mapping={"co2": "CO2"},
            ignore_missing=False,
        )


def test_substances_absent_from_the_inventory_are_skipped_quietly(
    gridded: Inventory, caplog
) -> None:
    """A CAMS inventory holds one substance, CORSO several."""
    points = _points([50.0, 25.0])
    points.gdfs["power"]["NOX"] = [1.0, 2.0]

    with caplog.at_level(logging.WARNING):
        gridded.subtract(points, **MAPPINGS)

    assert caplog.text == ""
    assert gridded.subtraction_summary["missing_columns"] == []
    np.testing.assert_allclose(
        gridded.gdf[("ene", "CO2")].to_numpy(), [50.0, 200.0, 300.0, 375.0]
    )


def test_subtracting_a_gridded_inventory_on_the_same_grid(
    gridded: Inventory, grid: RegularGrid
) -> None:
    other = Inventory.from_gdf(
        gpd.GeoDataFrame(
            {("ene", "CO2"): [1.0, 2.0, 3.0, 4.0]},
            geometry=grid.gdf.geometry,
            crs=WGS84,
        ),
        name="other",
    )
    other.grid = grid

    gridded.subtract(other)
    np.testing.assert_allclose(
        gridded.gdf[("ene", "CO2")].to_numpy(), [99.0, 198.0, 297.0, 396.0]
    )


def test_target_must_be_gridded() -> None:
    with pytest.raises(ValueError, match="must be defined on a grid"):
        _points([1.0]).subtract(_points([1.0]))


def test_unknown_policy_is_rejected(gridded: Inventory) -> None:
    with pytest.raises(ValueError, match="must be 'clip', 'raise' or 'allow'"):
        gridded.subtract(_points([1.0]), negative_policy="nope")


def test_mapping_may_cover_categories_that_are_absent(gridded: Inventory) -> None:
    """A shared mapping is a lookup table, not an assertion.

    ``CORSO_TO_CAMS_CATEGORIES`` names every CORSO sector, but a cropped
    inventory usually holds only some of them.
    """
    gridded.subtract(
        _points([50.0]),
        category_mapping={"power": "ene", "cement": "ind", "absent_sector": "ene"},
        substance_mapping={"co2": "CO2", "absent_substance": "CO2"},
    )

    np.testing.assert_allclose(
        gridded.gdf[("ene", "CO2")].to_numpy(), [50.0, 200.0, 300.0, 400.0]
    )


def test_warns_loudly_when_nothing_matches(gridded: Inventory) -> None:
    """A wrong mapping would otherwise leave the emissions counted twice."""
    with pytest.warns(RuntimeWarning, match="Nothing was subtracted"):
        gridded.subtract(
            _points([50.0]),
            category_mapping={"power": "does_not_exist"},
            substance_mapping={"co2": "CO2"},
        )
    with pytest.warns(RuntimeWarning, match="Nothing was subtracted"):
        # Wrong substance mapping: the substance is unknown to the inventory.
        gridded.subtract(_points([50.0]), category_mapping={"power": "ene"})


# The cells of the fixture grid are 1 degree wide, about 111 km: cell 0 has the
# cells 1 and 2 as direct neighbours and the cell 3 on its diagonal (157 km).
NEIGHBOURS_KM = 120.0


def test_search_radius_takes_the_shortfall_from_the_nearest_cells(
    gridded: Inventory,
) -> None:
    """Inventories often do not agree on the cell holding a source."""
    import warnings

    with warnings.catch_warnings():
        # Everything is removed, so there is nothing to warn about.
        warnings.simplefilter("error")
        gridded.subtract(_points([350.0]), search_radius=NEIGHBOURS_KM, **MAPPINGS)

    # Cell 0 holds 100 of the 350. The cell 2 is slightly closer than the
    # cell 1 (same latitude) and supplies the other 250.
    np.testing.assert_allclose(
        gridded.gdf[("ene", "CO2")].to_numpy(), [0.0, 200.0, 50.0, 400.0]
    )
    np.testing.assert_allclose(gridded.gdf[("ind", "CO2")].to_numpy(), ORIGINAL_IND)
    summary = gridded.subtraction_summary
    assert summary["removed_kg_y"][("ene", "CO2")] == pytest.approx(350.0)
    assert summary["removed_from_neighbours_kg_y"][("ene", "CO2")] == pytest.approx(
        250.0
    )
    assert summary["clipped_cells"] == {("ene", "CO2"): [0]}
    assert "within 120 km" in gridded.history[-1]


def test_search_radius_does_not_reach_further(gridded: Inventory) -> None:
    with pytest.warns(RuntimeWarning, match="100 of 700 kg/y could not be removed"):
        gridded.subtract(_points([700.0]), search_radius=NEIGHBOURS_KM, **MAPPINGS)

    # The two neighbours are emptied, the diagonal cell is out of reach.
    np.testing.assert_allclose(
        gridded.gdf[("ene", "CO2")].to_numpy(), [0.0, 0.0, 0.0, 400.0]
    )

    small_radius = Inventory.from_gdf(gridded.gdf_original.copy(), name="again")
    small_radius.grid = gridded.grid
    with pytest.warns(RuntimeWarning, match="clipped to zero"):
        small_radius.subtract(_points([700.0]), search_radius=50.0, **MAPPINGS)
    np.testing.assert_allclose(
        small_radius.gdf[("ene", "CO2")].to_numpy(), [0.0, 200.0, 300.0, 400.0]
    )


def test_spread_remainder_keeps_the_total_of_the_category(gridded: Inventory) -> None:
    """For inventories agreeing on the total but not on its distribution."""
    gridded.subtract(_points([550.0]), spread_remainder=True, **MAPPINGS)

    # 450 are missing in cell 0: half of the 900 the other cells hold.
    np.testing.assert_allclose(
        gridded.gdf[("ene", "CO2")].to_numpy(), [0.0, 100.0, 150.0, 200.0]
    )
    np.testing.assert_allclose(gridded.gdf[("ind", "CO2")].to_numpy(), ORIGINAL_IND)
    summary = gridded.subtraction_summary
    assert summary["removed_kg_y"][("ene", "CO2")] == pytest.approx(550.0)
    assert summary["removed_by_spreading_kg_y"][("ene", "CO2")] == pytest.approx(450.0)
    assert "spread over the grid" in gridded.history[-1]


def test_neighbours_are_used_before_spreading(gridded: Inventory) -> None:
    gridded.subtract(
        _points([700.0]),
        search_radius=NEIGHBOURS_KM,
        spread_remainder=True,
        **MAPPINGS,
    )

    # 500 from the two neighbours, the last 100 from what is left: cell 3.
    np.testing.assert_allclose(
        gridded.gdf[("ene", "CO2")].to_numpy(), [0.0, 0.0, 0.0, 300.0]
    )
    summary = gridded.subtraction_summary
    assert summary["removed_from_neighbours_kg_y"][("ene", "CO2")] == pytest.approx(
        500.0
    )
    assert summary["removed_by_spreading_kg_y"][("ene", "CO2")] == pytest.approx(100.0)


def test_spreading_cannot_remove_more_than_the_category_holds(
    gridded: Inventory,
) -> None:
    with pytest.warns(RuntimeWarning, match="1000 of 2000 kg/y could not be removed"):
        gridded.subtract(_points([2000.0]), spread_remainder=True, **MAPPINGS)
    np.testing.assert_allclose(gridded.gdf[("ene", "CO2")].to_numpy(), 0.0)


@pytest.mark.parametrize(
    "options", [{"search_radius": 10.0}, {"spread_remainder": True}]
)
def test_redistribution_needs_the_clip_policy(gridded: Inventory, options) -> None:
    with pytest.raises(ValueError, match="need negative_policy='clip'"):
        gridded.subtract(_points([1.0]), negative_policy="allow", **options, **MAPPINGS)
