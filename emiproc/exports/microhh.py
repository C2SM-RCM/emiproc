"""Export an emiproc inventory to the horizontal grid of MicroHH."""

from __future__ import annotations

import logging
from os import PathLike
from pathlib import Path

import numpy as np
import pandas as pd
import pyproj
import xarray as xr
from pandas.tseries.frequencies import to_offset

from emiproc.exports.netcdf import nc_cf_attributes
from emiproc.exports.utils import get_temporally_scaled_array, write_netcdf
from emiproc.grids import RegularGrid, WGS84
from emiproc.inventories import Category, Inventory, Substance
from emiproc.utils.constants import SEC_PER_YR
from emiproc.utils.translators import inv_to_xarray

logger = logging.getLogger(__name__)

#: Unit of the emissions written in the MicroHH files.
MICROHH_FLUX_UNIT = "kg m-2 s-1"


def _time_range(
    inv: Inventory,
    time_range: pd.DatetimeIndex | int | None,
    freq: str,
    has_profiles: bool,
) -> pd.DatetimeIndex:
    """Return the time steps to write."""
    if isinstance(time_range, pd.DatetimeIndex):
        return time_range
    if time_range is not None and not isinstance(time_range, (int, np.integer)):
        raise TypeError(
            f"`time_range` must be a pd.DatetimeIndex or an int, got"
            f" {type(time_range)}."
        )
    year = inv.year if time_range is None else int(time_range)
    if year is None:
        raise ValueError(
            "The inventory has no year, so the time range cannot be inferred."
            " Give `time_range=` explicitly."
        )
    if time_range is None and not has_profiles:
        # Time independent emissions: a single time step.
        return pd.DatetimeIndex([pd.Timestamp(f"{year}-01-01")])
    return pd.date_range(
        start=f"{year}-01-01", end=f"{year + 1}-01-01", freq=freq, inclusive="left"
    )


def _same_grid(grid: object, target: RegularGrid) -> bool:
    """Whether ``grid`` is ``target``, or an identical regular grid.

    The grid is compared rather than the geometry of the inventory, because
    :py:func:`~emiproc.regrid.remap_inventory` keeps the CRS of the inventory
    and sets its ``grid`` to the target grid.
    """
    if grid is target:
        return True
    if not isinstance(grid, RegularGrid):
        return False
    return (
        pyproj.CRS.from_user_input(grid.crs) == pyproj.CRS.from_user_input(target.crs)
        and (grid.nx, grid.ny) == (target.nx, target.ny)
        and np.allclose(
            [grid.xmin, grid.ymin, grid.dx, grid.dy],
            [target.xmin, target.ymin, target.dx, target.dy],
        )
    )


def _time_bounds(time_range: pd.DatetimeIndex, freq: str) -> np.ndarray:
    """Return the ``(n_times, 2)`` averaging intervals of the time steps."""
    starts = time_range.to_numpy()
    if len(starts) > 1:
        last = starts[-1] + (starts[-1] - starts[-2])
    else:
        last = (pd.Timestamp(starts[-1]) + to_offset(freq)).to_datetime64()
    ends = np.concatenate([starts[1:], [last]])
    return np.column_stack([starts, ends])


def export_to_microhh(
    inv: Inventory,
    grid: RegularGrid,
    output_file: PathLike,
    time_range: pd.DatetimeIndex | int | None = None,
    freq: str = "MS",
    substances: list[Substance] | None = None,
    categories: list[Category] | None = None,
    add_total: bool = True,
    molecular_weight: float | None = None,
) -> Path:
    """Export an inventory on a MicroHH grid to a MicroHH emission NetCDF file.

    The inventory must already be on ``grid``: remap it first with
    :py:func:`~emiproc.regrid.remap_inventory`. Its temporal profiles are used
    to resolve the emissions on the time axis. One ``emi_<substance>``
    variable is written per substance, with dimensions
    ``(time, category, y, x)`` and units ``kg m-2 s-1``.

    :arg inv: The inventory to export, on ``grid``.
    :arg grid: The MicroHH grid, see :py:class:`~emiproc.grids.MicroHHGrid`.
        It must use a projected CRS.
    :arg output_file: Path of the NetCDF file to write. An existing file is
        replaced, even when it is still open elsewhere.
    :arg time_range: The time steps to write. An integer is read as a year.
        By default the year of the inventory is used with ``freq``, or a
        single time step when the inventory has no temporal profiles.
    :arg freq: Frequency of the default time range, monthly by default. It
        also sets the averaging interval of a single time step.
        See :py:func:`pandas.date_range`.
    :arg substances: Substances to export, all of them by default.
    :arg categories: Categories to export, all of them by default.
    :arg add_total: Whether to add an ``emi_<substance>_total`` variable
        holding the sum over the categories.
    :arg molecular_weight: Optional molar mass of the substance in g/mol,
        written as the ``molecular_weight`` attribute. Pass for example
        ``cams.molecular_weight``, as the remapped inventory no longer carries
        it.

    :return: The path of the file written.
    """
    target_crs = pyproj.CRS.from_user_input(grid.crs)
    if target_crs.is_geographic:
        raise ValueError("The target MicroHH grid must use a projected CRS.")
    if inv.gdf is None or inv.gdfs or not _same_grid(getattr(inv, "grid", None), grid):
        raise ValueError(
            f"{inv} is not on the MicroHH grid {grid.name!r}. Remap it first with"
            " `remap_inventory(inv, grid, weights_file=...)`."
        )

    has_profiles = (
        inv.t_profiles_groups is not None and inv.t_profiles_indexes is not None
    )
    time_range = _time_range(inv, time_range, freq, has_profiles)

    # kg/y per cell, scaled along the time axis by the temporal profiles.
    if has_profiles:
        da = get_temporally_scaled_array(inv, time_range, sum_over_cells=False)
    else:
        logger.info(
            "%s has no temporal profiles, the emissions are exported as"
            " constant over the %d time step(s).",
            inv,
            len(time_range),
        )
        da = inv_to_xarray(inv).expand_dims(time=time_range)
    # `Inventory.categories` and `.substances` are built from sets, so their
    # order varies between runs. Sort them to keep the output reproducible.
    da = da.sel(
        substance=(
            sorted(da["substance"].values, key=str)
            if substances is None
            else list(substances)
        ),
        category=(
            sorted(da["category"].values, key=str)
            if categories is None
            else list(categories)
        ),
    )

    target_areas = np.asarray(grid.cell_areas, dtype=float)
    # kg/y/cell -> kg/s/cell -> kg m-2 s-1
    da = da / SEC_PER_YR / xr.DataArray(target_areas, dims="cell")

    # Unstack the flat cell dimension onto the 2D grid.
    nx, ny = grid.shape
    da = da.assign_coords(
        xr.Coordinates.from_pandas_multiindex(
            pd.MultiIndex.from_arrays(
                [np.repeat(np.arange(nx), ny), np.tile(np.arange(ny), nx)],
                names=["x", "y"],
            ),
            "cell",
        )
    )
    da = da.unstack("cell").transpose("time", "category", "substance", "y", "x")

    projected_x, projected_y = np.meshgrid(grid.lon_range, grid.lat_range)
    to_lonlat = pyproj.Transformer.from_crs(target_crs, WGS84, always_xy=True)
    longitude, latitude = to_lonlat.transform(projected_x, projected_y)

    data_vars = {}
    for substance in da["substance"].values:
        values = da.sel(substance=substance).values
        name = f"emi_{substance}"
        attrs = {
            "units": MICROHH_FLUX_UNIT,
            "substance": str(substance),
            "grid_mapping": "crs",
        }
        if molecular_weight is not None:
            attrs["molecular_weight"] = float(molecular_weight)
            attrs["molecular_weight_units"] = "g mole-1"
        data_vars[name] = (
            ("time", "category", "y", "x"),
            values,
            {"long_name": f"{substance} emission flux", **attrs},
        )
        if add_total:
            data_vars[f"{name}_total"] = (
                ("time", "y", "x"),
                values.sum(axis=1),
                {"long_name": f"total {substance} emission flux", **attrs},
            )

    data_vars.update(
        {
            "cell_area": (
                ("y", "x"),
                target_areas.reshape(grid.shape).T,
                {"long_name": "horizontal cell area", "units": "m2"},
            ),
            "longitude": (
                ("y", "x"),
                longitude,
                {"standard_name": "longitude", "units": "degrees_east"},
            ),
            "latitude": (
                ("y", "x"),
                latitude,
                {"standard_name": "latitude", "units": "degrees_north"},
            ),
            "time_bnds": (
                ("time", "bounds"),
                _time_bounds(time_range, freq),
                {"long_name": "emission averaging interval"},
            ),
            "crs": ((), 0, target_crs.to_cf()),
        }
    )

    additional_attributes: dict[str, str] = {
        "target_grid": grid.name,
        "emiproc_history": str(inv.history),
    }
    if inv.year is not None:
        additional_attributes["inventory_year"] = str(inv.year)

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={
            "time": (
                "time",
                time_range.to_numpy(),
                {"standard_name": "time", "bounds": "time_bnds"},
            ),
            "category": (
                "category",
                [str(category) for category in da["category"].values],
                {"long_name": "emission category"},
            ),
            "x": (
                "x",
                grid.lon_range - grid.xmin,
                {
                    "long_name": "MicroHH local scalar-cell x coordinate",
                    "units": "m",
                    "axis": "X",
                },
            ),
            "y": (
                "y",
                grid.lat_range - grid.ymin,
                {
                    "long_name": "MicroHH local scalar-cell y coordinate",
                    "units": "m",
                    "axis": "Y",
                },
            ),
            "easting": (
                "x",
                grid.lon_range,
                {"standard_name": "projection_x_coordinate", "units": "m"},
            ),
            "northing": (
                "y",
                grid.lat_range,
                {"standard_name": "projection_y_coordinate", "units": "m"},
            ),
            "bounds": [0, 1],
        },
        attrs=nc_cf_attributes(
            title="emiproc emissions on a MicroHH grid",
            source=inv.name,
            history=f"Remapped and temporally resolved by emiproc from {inv}.",
            additional_attributes=additional_attributes,
        ),
    )

    reference_year = inv.year if inv.year is not None else time_range[0].year
    time_encoding = {
        "units": f"seconds since {reference_year}-01-01 00:00:00",
        "calendar": "proleptic_gregorian",
        "dtype": "int64",
    }
    ds["time"].encoding.update(time_encoding)
    ds["time_bnds"].encoding.update(time_encoding)
    return write_netcdf(ds, Path(output_file).with_suffix(".nc"))


__all__ = ["MICROHH_FLUX_UNIT", "export_to_microhh"]
