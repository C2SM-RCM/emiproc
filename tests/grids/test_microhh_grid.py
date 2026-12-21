import numpy as np

from emiproc.grids import MicroHHGrid


def test_microhh_grid_local_coordinates_and_anchor() -> None:
    grid = MicroHHGrid(
        xsize=10_000,
        ysize=8_000,
        itot=2,
        jtot=2,
        lon=0,
        lat=0,
        anchor="center",
        crs="EPSG:3857",
    )

    np.testing.assert_allclose(grid.x, [2500, 7500])
    np.testing.assert_allclose(grid.y, [2000, 6000])
    assert grid.nx == 2
    assert grid.ny == 2
    assert grid.x_offset == -5000
    assert grid.y_offset == -4000


def test_microhh_grid_infers_utm_crs() -> None:
    grid = MicroHHGrid(
        xsize=1_000,
        ysize=1_000,
        itot=2,
        jtot=2,
        lon=8.54,
        lat=47.38,
    )

    assert grid.crs.to_epsg() == 32632


def test_bbox_wgs84_covers_the_rotated_domain() -> None:
    import geopandas as gpd

    grid = MicroHHGrid(
        xsize=300_000, ysize=200_000, itot=30, jtot=20, lon=14.46, lat=51.83
    )

    west, south, east, north = grid.bbox_wgs84

    assert west < 14.46 < east and south < 51.83 < north
    cells = gpd.GeoSeries(grid.cells_as_polylist, crs=grid.crs).to_crs(4326)
    cell_west, cell_south, cell_east, cell_north = cells.total_bounds
    assert west <= cell_west + 1e-9 and east >= cell_east - 1e-9
    assert south <= cell_south + 1e-9 and north >= cell_north - 1e-9
    # Not much larger than the domain itself.
    assert (east - west) - (cell_east - cell_west) < 0.01
