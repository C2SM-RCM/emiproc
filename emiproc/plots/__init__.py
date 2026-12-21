"""Few plot functions for the emiproc package."""

from __future__ import annotations

import itertools
import logging
from os import PathLike
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib as mpl
from matplotlib.collections import PolyCollection
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm, SymLogNorm

from emiproc.grids import RegularGrid
from emiproc.inventories import Inventory
from emiproc.plots import nclcmaps
from emiproc.regrid import get_weights_mapping, weights_remap
from emiproc.utilities import get_natural_earth
from emiproc.exports.utils import get_temporally_scaled_array
from emiproc.utils.constants import SEC_PER_YR
from emiproc.profiles.temporal.operators import get_pandas_lower_resolution


def explore_multilevel(gdf: gpd.GeoDataFrame, colum: Any, logscale: bool = False):
    """Explore a multilevel GeodataFrame.

    There is a bug with multilevel datframes that makes them impossible
    to call with the gpd.explore method.
    You can use this instead.
    """
    col_name = str(colum)
    # Deep copy to avoid changing anything
    data = gdf[colum].copy(deep=True)
    if logscale:
        data.loc[data == 0] = np.nan
        data = np.log(data)
    gdf_plot = gpd.GeoDataFrame({col_name: data}, geometry=gdf.geometry)
    return gdf_plot.explore(gdf[colum])


def explore_inventory(
    inv: Inventory, category: None | str = None, substance: None | str = None
):
    """Explore the emission of an inventory."""
    # First check if the data is available
    if inv.gdf is None:
        if category is not None and substance is not None:
            on_others_gdfs = category in inv.gdfs and substance in inv.gdfs[category]
            return inv.gdfs[category].explore()
        # TODO: implement some checks
        raise NotImplementedError()
    elif (
        category is not None
        and category not in inv.gdfs
        and category not in inv.gdf.columns
    ):
        raise IndexError(f"Category '{category}' not in inventory '{inv}'")
    elif (
        substance is not None
        and all((substance not in gdf for gdf in inv.gdfs))
        and substance not in inv.gdf.columns.swaplevel(0, 1)
    ):
        raise IndexError(f"Substance '{substance}' not in inventory '{inv}'")
    elif (
        substance is not None
        and category is not None
        and (category, substance) not in inv.gdf
        and (category not in inv.gdfs or substance not in inv.gdfs[category])
    ):
        raise IndexError(
            f"Substance '{substance}' for Category '{category}' not in inventory '{inv}'"
        )
    else:
        # Valid choice
        pass

    if category is None and substance is None:
        gdf = gpd.GeoDataFrame(
            geometry=pd.concat(
                [inv.geometry, *(gdf.geometry for gdf in inv.gdfs.values())]
            ),
            crs=inv.crs,
        )
        return gdf.explore()
    elif category is not None and substance is None:

        gdf = gpd.GeoDataFrame(
            geometry=pd.concat(
                ([inv.geometry] if category in inv.gdf.columns else [])
                + ([inv.gdfs[category].geometry] if category in inv.gdfs else [])
            ),
            crs=inv.crs,
        )
        return gdf.explore()
    elif category is not None and substance is not None:
        on_main_grid = (category, substance) in inv.gdf.columns
        on_others_gdfs = category in inv.gdfs and substance in inv.gdfs[category]
        gdf = gpd.GeoDataFrame(
            {
                str((category, substance)): pd.concat(
                    ([inv.gdf[(category, substance)]] if on_main_grid else [])
                    + ([inv.gdfs[category][substance]] if on_others_gdfs else [])
                )
            },
            geometry=pd.concat(
                ([inv.geometry] if on_main_grid else [])
                + ([inv.gdfs[category].geometry] if on_others_gdfs else [])
            ),
            crs=inv.crs,
        )
        return gdf.explore(gdf[str((category, substance))])
    else:
        raise NotImplementedError()


def plot_inventory(
    inv: Inventory,
    figsize: tuple[int, int] | None = None,
    q: float = 0.001,
    vmin: None | float = None,
    vmax: None | float = None,
    cmap=nclcmaps.cmap("iridescent"),
    symcmap="RdBu_r",
    spec_lims: None | tuple[float] | str = None,
    out_dir: PathLike | None = None,
    axis_formatter: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    add_country_borders: bool = False,
    total_only: bool = False,
    bare_plot: bool = False,
    reverse_y: bool = False,
    temporal_freq: str | None = None,
    poly_collection_kwargs: dict[str, Any] = {
        "edgecolors": "black",
        "linewidth": 0.04,
        # AA will help show the line when set to true
        "antialiased": True,
        # "alpha": 0.6,
    },
    country_borders_kwargs: dict[str, Any] = {},
    show_total_temporal_emissions: bool = True,
):
    """Plot an inventory.

    Will plot all the combination of substnaces/category of the inventory.
    Will also plot the total emission for each substance.

    :arg inv: the inventory to plot
    :arg figsize: the size of the figure. As in matplotlib.
    :arg q: the quantile to use for the vmax and vmin.
        Will be used to remove the outliers.
    :arg vmin: the minimum value to use for the colorbar.
        Will override the q parameter.
    :arg vmax: Same as vmin but for the maximum value.
    :arg cmap: the colormap to use. As in matplotlib.
    :arg symcmap: the symetric colormap to use when:str  there are negative values.
        As in matplotlib.
    :arg spec_lims: the limits of the plot. As in matplotlib.
        If "grid", will use the grid cell coordinates.
    :arg out_dir: the directory where to save the plots. If None, will show the plots.
    :arg axis_formatter: for example "{x:6.0f}" will show 6 number and 0
        after the . , which is useful for swiss coordinates.
    :arg add_country_borders: if True, will add country borders to the plot.
    :arg total_only: if True, will plot only the total emissions.
    :arg bare_plot: if True, removes
        all non-data elements (axes, labels, title and colorbar).
    :arg reverse_y: if True, will reverse the y-axis.
    :arg poly_collection_kwargs: additional keyword arguments for the PolyCollection.
    :arg country_borders_kwargs: additional keyword arguments for the country borders.
        See `geopandas.Geoseries.plot` for more information.
    :arg show_total_temporal_emissions: if True, will plot the total emissions
        for each substance in the temporal plot.
    """

    logger = logging.getLogger(__name__)
    grid = inv.grid
    grid_shape = (grid.nx, grid.ny)
    is_regular = issubclass(type(grid), RegularGrid)
    logger.info(f"Grid is regular: {is_regular}")

    def get_vmax(data: np.ndarray) -> float:
        if vmax is not None:
            return vmax
        return np.quantile(data, 1 - q)

    def get_vmin(data: np.ndarray) -> float:
        if vmin is not None:
            return vmin
        return np.quantile(data, q)

    def get_norm_and_cmap(data: np.ndarray) -> tuple[mpl.colors.Normalize, str]:
        if np.any(data < 0):
            abs_values = np.abs(data)
            vmax_ = get_vmax(abs_values)
            vmin_ = get_vmin(abs_values)
            # Use symlog instead
            return SymLogNorm(linthresh=vmin_, vmin=-vmax_, vmax=vmax_), symcmap
        else:
            return LogNorm(vmin=get_vmin(data), vmax=get_vmax(data)), cmap

    if len(inv.categories) == 1:
        logger.info("Only one category, will plot only the total emissions")
        total_only = True

    x_min, y_min, x_max, y_max = grid.gdf.total_bounds

    if not spec_lims:
        spec_lims = (x_min, x_max, y_min, y_max)
    elif spec_lims == "grid":
        spec_lims = (0, grid.nx, 0, grid.ny)
        if x_label is None:
            x_label = "grid cell x"
        if y_label is None:
            y_label = "grid cell y"
    else:
        spec_lims = tuple(spec_lims)

    if add_country_borders:
        if grid.crs is None:
            raise ValueError(
                "Grid has no CRS, cannot add country borders. "
                "Please set the grid CRS or set add_country_borders to False."
            )
        gdf_countries = get_natural_earth(
            resolution="10m", category="cultural", name="admin_0_countries"
        )
        # Set to the same CRS as the grid
        gdf_countries = gdf_countries.to_crs(grid.crs)
        # Crop the countries to the grid
        gdf_countries = gdf_countries.cx[x_min:x_max, y_min:y_max].clip_by_rect(
            x_min, y_min, x_max, y_max
        )

        def add_country_borders(ax: mpl.axes.Axes):
            country_borders_kwargs.setdefault("color", "black")
            country_borders_kwargs.setdefault("linewidth", 0.5)
            gdf_countries.boundary.plot(ax=ax, **country_borders_kwargs)

    else:
        add_country_borders = lambda ax: None

    if x_label is None:
        x_label = "lon [°]"
    if y_label is None:
        y_label = "lat [°]"

    def add_ax_info(ax: mpl.axes.Axes):
        if axis_formatter is not None:
            ax.xaxis.set_major_formatter(axis_formatter)
            ax.yaxis.set_major_formatter(axis_formatter)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

    def set_lims(ax: mpl.axes.Axes):

        ax.set_xlim(spec_lims[0], spec_lims[1])
        ax.set_ylim(spec_lims[2], spec_lims[3])

    if out_dir is not None:
        plt.ioff()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    def save_or_show(fig: plt.Figure, file_name: str):
        if out_dir:
            fig.savefig(out_dir / f"{file_name}.png")
            fig.clear()
        else:
            plt.show()
        plt.close(fig)

    per_substances_per_sector_emissions = {}
    for sub in sorted(inv.substances):
        per_sector_emissions = {}
        per_substances_per_sector_emissions[sub] = per_sector_emissions
        total_sub_emissions = np.zeros(grid_shape).T
        for cat in sorted(inv.categories):
            if (cat, sub) not in inv.gdf:
                # TODO: this will miss point sources for the total_sub_emissions
                # And also miss point sources for that category
                logger.info(f"passsed {sub},{cat} no data")
                continue
            emissions = inv.gdf[(cat, sub)].copy(deep=True).to_numpy()
            if cat in inv.gdfs and sub in inv.gdfs[cat]:
                if out_dir:
                    weights_file = out_dir / f".emiproc_weights_{inv.name}_gdfs_{cat}"
                else:
                    weights_file = None
                weights_mapping = get_weights_mapping(
                    weights_file, inv.gdfs[cat], inv.gdf, loop_over_inv_objects=True
                )

                gdfs_emissions = weights_remap(
                    weights_mapping, inv.gdfs[cat][sub], len(emissions)
                )
                # TODO: could check and plot only the point sources as well
                emissions = emissions + gdfs_emissions

            per_sector_emissions[cat] = np.sum(emissions)

            # from ha to m2
            emissions = emissions / inv.cell_areas
            y_slice = slice(None, None, 1 if reverse_y else -1)
            emissions = emissions.reshape(grid_shape).T[y_slice, :]
            total_sub_emissions += emissions

            if not np.any(emissions):
                logger.info(f"passsed {sub},{cat} no emissions")
                continue

            if total_only:
                continue

            if figsize is None:
                figsize = (14, round(12 * (y_max - y_min) / (x_max - x_min)))

            fig, ax = plt.subplots(
                figsize=figsize,
                # gridspec_kw={"right": 0.9, "wspace": 0},
            )

            # Check if there are values below 0
            emission_non_zero_values = emissions[
                (emissions != 0) & (~np.isnan(emissions))
            ]
            if len(emission_non_zero_values) == 0:
                logger.info(f"passsed {sub},{cat} no emissions")
                continue

            norm, this_cmap = get_norm_and_cmap(emission_non_zero_values)
            if is_regular:
                im = ax.imshow(
                    emissions,
                    norm=norm,
                    cmap=this_cmap,
                    extent=spec_lims,
                )
            else:
                # Plot only polygons, otherwise, it will be weird with the multipolygon
                # hiding parts of the grid
                mask_polygons = (grid.gdf.geometry.geom_type == "Polygon").to_numpy()
                im = PolyCollection(
                    (
                        grid.corners[mask_polygons]
                        if hasattr(grid, "corners") and grid.corners is not None
                        # Get the coordinates of the polygons
                        else grid.gdf.geometry[mask_polygons].apply(
                            lambda geom: geom.exterior.coords
                        )
                    ),
                    cmap=this_cmap,
                    norm=norm,
                    **poly_collection_kwargs,
                )
                im.set_array(emissions.flatten()[mask_polygons])
                ax.add_collection(im)
            set_lims(ax)
            if bare_plot:
                ax.set_axis_off()
            else:
                add_ax_info(ax)
                ax.set_title(
                    f"{sub} - {cat}: " f"{per_sector_emissions[cat]:.2} " f"kg/y"
                )
                fig.colorbar(
                    im,
                    label="kg/y/m2",
                    extend="both",
                    extendfrac=0.02,
                    # cax=cax,
                )

            add_country_borders(ax)

            fig.tight_layout()

            save_or_show(fig, f"raster_{sub}_{cat}")

        if not np.any(total_sub_emissions):
            logger.info(f"passsed {sub},total_emissions, no emissions")
            continue

        fig, ax = plt.subplots(figsize=figsize)

        emission_non_zero_values = total_sub_emissions[
            (total_sub_emissions != 0) & (~np.isnan(total_sub_emissions))
        ]
        if len(emission_non_zero_values) == 0:
            logger.info(f"passsed {sub},total_emissions, no emissions")
            continue

        norm, this_cmap = get_norm_and_cmap(emission_non_zero_values)

        if is_regular:
            im = ax.imshow(
                total_sub_emissions,
                norm=norm,
                cmap=this_cmap,
                extent=spec_lims,
            )
        else:
            mask_polygons = (grid.gdf.geometry.geom_type == "Polygon").to_numpy()
            im = PolyCollection(
                (
                    grid.corners[mask_polygons]
                    if hasattr(grid, "corners") and grid.corners is not None
                    # Get the coordinates of the polygons
                    else grid.gdf.geometry[mask_polygons].apply(
                        lambda geom: geom.exterior.coords
                    )
                ),
                cmap=this_cmap,
                norm=norm,
                **poly_collection_kwargs,
            )
            im.set_array(total_sub_emissions.flatten()[mask_polygons])
            ax.add_collection(im)

        set_lims(ax)
        if bare_plot:
            ax.set_axis_off()
        else:
            ax.set_title(
                f"Total {sub}: " f"{sum(per_sector_emissions.values()):.2} " f"kg/y"
            )
            fig.colorbar(
                im,
                label="kg/y/m2",
                extend="both",
                extendfrac=0.02,
                # cax=cax,
            )

            add_ax_info(ax)

        add_country_borders(ax)
        fig.tight_layout()

        save_or_show(fig, f"raster_total_{sub}")

    # A bar plot of the total emissions for each substances and each category
    sorted_categories = sorted(inv.categories)
    n_substances = len(inv.substances)
    fig, axes = plt.subplots(
        figsize=(len(inv.categories) * 1.0, n_substances * 2.6),
        nrows=n_substances,
        sharex=True,
    )

    color_iter = itertools.cycle(plt.rcParams["axes.prop_cycle"])
    colors_of_categories = {cat: next(color_iter)["color"] for cat in sorted_categories}
    for i, sub in enumerate(inv.substances):
        if n_substances > 1:
            ax = axes[i]
        else:
            ax = axes
        for j, cat in enumerate(sorted_categories):
            ax.bar(
                j,
                per_substances_per_sector_emissions[sub].get(cat, 0),
                color=colors_of_categories.get(cat, "black"),
            )
        ax.set_ylabel(sub)

    # Add ticks on the last ax (the one at the bottom)
    ax.set_xticks(range(len(sorted_categories)))
    ax.set_xticklabels(sorted_categories, rotation=45, ha="right")

    fig.suptitle("Total emissions per category and substance [kg/y]")
    fig.tight_layout()

    save_or_show(fig, "barplot_total_emissions")

    if hasattr(inv, "t_profiles_groups") and inv.t_profiles_groups is not None:

        if inv.year is None:
            raise ValueError(
                "inv.year is None. Cannot generate temporally scaled array without a valid year."
            )
        if temporal_freq is None:
            temporal_freq = get_pandas_lower_resolution(inv.t_profiles_groups)
        try:
            da = get_temporally_scaled_array(
                inv,
                inv.year,
                sum_over_cells=True,
                freq=temporal_freq,
            )
        except Exception as e:
            logger.exception(
                f"Cannot plot temporal emissions. "
                f"Failed to get temporally scaled array for {inv}."
            )
            return

        fig, axes = plt.subplots(
            figsize=(12, 4 * len(inv.substances)),
            nrows=len(inv.substances),
            sharex=True,
            squeeze=False,
        )
        method = "step" if temporal_freq == "MS" else "plot"
        kwargs = {"where": "post"} if method == "step" else {}
        for i_sub, sub in enumerate(inv.substances):
            ax = axes[i_sub, 0]
            min_value, max_value = 0, 0
            x = da.time.values
            if method == "step":
                x = np.append(x, x[-1] + da.time.diff("time").mean().values)
            total = np.zeros_like(x, dtype=float)
            for cat in sorted(inv.categories):
                serie = da.sel(category=cat, substance=sub).values
                if method == "step":
                    serie = np.append(serie, serie[-1])
                total += serie
                getattr(ax, method)(x, serie, label=cat, **kwargs)
                min_value = min(min_value, np.min(serie))
                max_value = max(max_value, np.max(serie))
            ax.set_ylabel(f"{sub} kg/y")
            if show_total_temporal_emissions and len(inv.categories) > 1:
                getattr(ax, method)(
                    x, total, label="total", color="black", alpha=0.5, **kwargs
                )
                min_value = min(min_value, np.min(total))
                max_value = max(max_value, np.max(total))
            scaling = 1.1
            ax.set_ylim(min_value * scaling, max_value * scaling)
        axes[-1, 0].legend()

        fig.suptitle("Temporal distribution of the inventory")

        save_or_show(fig, "temporal_profiles")


_SUBTRACTION_FIELDS = ("current", "original", "difference")
_MARK_STYLES = {
    "removed": {"color": "tab:cyan", "linewidth": 0.8},
    "clipped": {"color": "tab:red", "linewidth": 1.2},
}


def _selected_columns(
    inv: Inventory, substance: str, category: str | None
) -> list[tuple[str, str]]:
    columns = [
        (cat, sub)
        for cat, sub in inv._gdf_columns
        if sub == substance and (category is None or cat == category)
    ]
    if not columns:
        raise ValueError(
            f"No emissions of {substance=} and {category=} in the gridded"
            f" emissions of {inv}. Substances: {sorted(map(str, inv.substances))},"
            f" categories: {sorted(map(str, inv.categories))}."
        )
    return columns


def _require_subtraction(inv: Inventory) -> gpd.GeoDataFrame:
    if getattr(inv, "gdf_original", None) is None:
        raise ValueError(
            f"Nothing was subtracted from {inv}, so there is no original field."
            " Call `inv.subtract(...)` first."
        )
    return inv.gdf_original


def _field_values(
    inv: Inventory, substance: str, category: str | None, field: str
) -> np.ndarray:
    """Return the emissions of a field in kg/y per cell."""
    if field not in _SUBTRACTION_FIELDS:
        raise ValueError(f"{field=} must be one of {_SUBTRACTION_FIELDS}.")
    columns = _selected_columns(inv, substance, category)
    current = inv.gdf[columns].sum(axis=1).to_numpy(dtype=float)
    if field == "current":
        return current
    original = _require_subtraction(inv)[columns].sum(axis=1).to_numpy(dtype=float)
    return original if field == "original" else original - current


def _marked_cells(
    inv: Inventory,
    substance: str,
    category: str | None,
    mark_cells: bool | str,
) -> dict[str, np.ndarray]:
    """Return the boolean masks of the cells to outline, by style."""
    if mark_cells is False:
        return {}
    if mark_cells not in (True, "removed", "clipped"):
        raise ValueError(f"{mark_cells=} must be False, True, 'removed' or 'clipped'.")
    marks = {"removed": _field_values(inv, substance, category, "difference") > 0}
    if mark_cells == "clipped":
        clipped = np.zeros(len(inv.gdf), dtype=bool)
        summary = getattr(inv, "subtraction_summary", {}) or {}
        for (cat, sub), cells in summary.get("clipped_cells", {}).items():
            if sub == substance and (category is None or cat == category):
                clipped[list(cells)] = True
        marks["clipped"] = clipped
    return marks


def plot_emission_field(
    inv: Inventory,
    substance: str,
    category: str | None = None,
    field: str = "current",
    per_area: bool = True,
    ax: mpl.axes.Axes | None = None,
    cmap: str | mpl.colors.Colormap = "inferno_r",
    vmin: float | None = None,
    vmax: float | None = None,
    point_sources: Inventory | None = None,
    mark_cells: bool | str = False,
    colorbar: bool = True,
) -> mpl.axes.Axes:
    """Plot one gridded emission field of an inventory.

    Works for any inventory with a :py:attr:`~emiproc.inventories.Inventory.gdf`,
    whatever the shape of its cells. After
    :py:meth:`~emiproc.inventories.Inventory.subtract`, the field before the
    subtraction and the emissions removed can be plotted as well.

    :arg inv: The inventory to plot.
    :arg substance: The substance to plot.
    :arg category: The category to plot. By default the sum of all categories.
    :arg field: ``"current"`` (the emissions of the inventory),
        ``"original"`` (before the subtraction) or ``"difference"``
        (original minus current, i.e. the emissions removed).
    :arg per_area: Whether to plot fluxes in ``kg m-2 s-1`` rather than the
        emiproc ``kg y-1`` per cell.
    :arg ax: The axes to draw on. A new figure is created by default.
    :arg cmap: The colormap. Fields with negative values use ``"RdBu_r"``
        centered on zero instead.
    :arg vmin: Lower limit of the colorbar.
    :arg vmax: Upper limit of the colorbar.
    :arg point_sources: Optional inventory whose point sources (in
        :py:attr:`~emiproc.inventories.Inventory.gdfs`) are drawn on top.
    :arg mark_cells: Outline the cells where emissions were subtracted
        (``True`` or ``"removed"``), and additionally, in red, the cells where
        the subtraction was clipped at zero (``"clipped"``).
    :arg colorbar: Whether to draw a colorbar.

    :return: The axes.
    """
    values = _field_values(inv, substance, category, field)
    unit = "kg y-1"
    if per_area:
        values = values / SEC_PER_YR / np.asarray(inv.cell_areas, dtype=float)
        unit = "kg m-2 s-1"
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)

    # geopandas only applies vmin/vmax when no `norm` keyword is given at all.
    scale = {"vmin": vmin, "vmax": vmax}
    if np.nanmin(values) < 0:
        limit = np.nanmax(np.abs(values))
        scale = {"norm": mpl.colors.TwoSlopeNorm(vcenter=0.0, vmin=-limit, vmax=limit)}
        cmap = "RdBu_r"
    gpd.GeoDataFrame({"value": values}, geometry=inv.gdf.geometry).plot(
        column="value",
        ax=ax,
        cmap=cmap,
        **scale,
        legend=colorbar,
        legend_kwds={"label": f"{substance} [{unit}]", "shrink": 0.8},
    )

    for label, mask in _marked_cells(inv, substance, category, mark_cells).items():
        if mask.any():
            inv.gdf.geometry[mask].boundary.plot(
                ax=ax, label=f"{label} cells", **_MARK_STYLES[label]
            )

    if point_sources is not None:
        points = [
            gdf.geometry.to_crs(inv.gdf.crs) for gdf in point_sources.gdfs.values()
        ]
        if points:
            points = pd.concat(points)
            ax.scatter(
                points.x,
                points.y,
                marker="^",
                s=30,
                facecolors="none",
                edgecolors="tab:green",
                label="point sources",
            )

    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", fontsize="small")
    titles = {
        "current": "",
        "original": " before subtraction",
        "difference": " removed",
    }
    ax.set_title(f"{substance} {category or 'all categories'}{titles[field]}")
    return ax


def plot_subtraction(
    inv: Inventory,
    substance: str,
    category: str | None = None,
    difference: bool = False,
    point_sources: Inventory | None = None,
    mark_cells: bool | str = False,
    per_area: bool = True,
    cmap: str | mpl.colors.Colormap = "inferno_r",
    figsize: tuple[float, float] | None = None,
) -> tuple[mpl.figure.Figure, np.ndarray]:
    """Compare the emissions before and after :py:meth:`~emiproc.inventories.Inventory.subtract`.

    The field before and after the subtraction are drawn side by side with
    the same color scale, optionally followed by the emissions removed.
    See :py:func:`plot_emission_field` for the arguments.

    :arg difference: Whether to add a third panel with the emissions removed.

    :return: The figure and its axes.
    """
    _require_subtraction(inv)
    original = _field_values(inv, substance, category, "original")
    current = _field_values(inv, substance, category, "current")
    if per_area:
        areas = np.asarray(inv.cell_areas, dtype=float)
        original, current = (
            values / SEC_PER_YR / areas for values in (original, current)
        )
    both = np.concatenate([original, current])
    vmin, vmax = float(np.nanmin(both)), float(np.nanmax(both))

    fields = ["original", "current"] + (["difference"] if difference else [])
    fig, axes = plt.subplots(
        1,
        len(fields),
        figsize=figsize or (5.5 * len(fields), 4.5),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    for ax, field in zip(axes, fields):
        plot_emission_field(
            inv,
            substance,
            category=category,
            field=field,
            per_area=per_area,
            ax=ax,
            cmap=cmap,
            vmin=None if field == "difference" else vmin,
            vmax=None if field == "difference" else vmax,
            point_sources=point_sources,
            mark_cells=mark_cells,
        )
    axes[1].set_title(f"{substance} {category or 'all categories'} after subtraction")
    return fig, axes
