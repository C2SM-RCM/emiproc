"""Import CAMS-GLOB-ANT monthly emissions as an emiproc inventory.

CAMS-GLOB-ANT contains monthly mean emission fluxes on a regular 0.1 degree
latitude/longitude grid. This module keeps those monthly fluxes unchanged;
model-specific export functions live in :mod:`emiproc.exports`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from os import PathLike
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from emiproc.grids import (
    BoundingBox,
    RectilinearGrid,
    RegularGrid,
    WGS84,
    WGS84_NSIDC,
)
from emiproc.inventories import Inventory
from emiproc.profiles.temporal.composite import CompositeTemporalProfiles
from emiproc.profiles.temporal.profiles import MounthsProfile
from emiproc.profiles.utils import ratios_dataarray_to_profiles
from emiproc.utilities import SEC_PER_YR

logger = logging.getLogger(__name__)

CAMS_FLUX_UNIT = "kg m-2 s-1"

#: One CAMS-GLOB-ANT file.
CAMSFile = str | PathLike
#: One or several CAMS-GLOB-ANT files.
CAMSFiles = CAMSFile | Sequence[CAMSFile]
#: Molar weights of the summed files, either one per file in the order of the
#: files, or a mapping from the species (ex. ``"propene"``), file name or path.
LumpingWeights = Mapping[str, float] | Iterable[float]

#: Equivalent CAMS substance labels, after removing everything but letters and
#: digits and upper casing, ex. ``"CO2_ex_s_c"`` -> ``"CO2EXSC"``. The ANT
#: files use the formula (``CO2_ex_s_c``, ``CO2_s_c``) and the SHIP files the
#: name (``Carbon dioxide``, ``Carbon monoxide``).
SUBSTANCE_ALIASES = {
    "CO2EXSC": "CO2",
    "CO2SC": "CO2",
    "CARBONDIOXIDE": "CO2",
    "CARBONMONOXIDE": "CO",
}


def _canonical_substance(substance: str) -> str:
    """Return a common name for equivalent CAMS substance labels."""
    normalized = re.sub(r"[^A-Z0-9]", "", substance.upper())
    return SUBSTANCE_ALIASES.get(normalized, substance.strip())


def _infer_year(ds: xr.Dataset, path: Path) -> int:
    """Infer the inventory year without decoding CAMS' ``months since`` axis."""
    units = str(ds["time"].attrs.get("units", ""))
    match = re.search(r"(?:months|days) since (\d{4})-", units)
    if match:
        return int(match.group(1))

    match = re.search(r"_(\d{4})\.nc$", path.name)
    if match:
        return int(match.group(1))

    raise ValueError(
        "Could not infer the CAMS-GLOB-ANT year from the time units or filename."
    )


def _infer_substance(ds: xr.Dataset, variables: list[str], path: Path) -> str:
    """Infer the chemical species name from CAMS variable metadata."""
    candidates = ["sum", *variables]
    for variable in candidates:
        if variable not in ds:
            continue
        long_name = str(ds[variable].attrs.get("long_name", ""))
        match = re.search(r"Emissions of (.+?) for ", long_name)
        if match:
            return match.group(1).strip()
        match = re.match(r"(.+?) emissions(?:\s|$)", long_name, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()

        standard_name = str(ds[variable].attrs.get("standard_name", ""))
        match = re.search(r"mass_content_of_(.+?)_due_to_emission", standard_name)
        if match:
            return match.group(1).replace("_", " ").strip()

        bare_long_name = re.sub(
            r"\s*\([^)]*\)\s*$", "", long_name, flags=re.IGNORECASE
        ).strip()
        if bare_long_name:
            return bare_long_name

    match = re.match(
        r"CAMS-GLOB-(?:ANT|BIO|OCE|SHIP)_v[^_]+_(.+)_\d{4}\.nc$",
        path.name,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).replace("-", " ")

    raise ValueError(
        "Could not infer the substance. Pass it explicitly with `substance=`."
    )


def _time_index_for_date(
    ds: xr.Dataset,
    path: Path,
    requested_date: datetime,
) -> int:
    """Return the monthly or daily time index containing ``requested_date``."""
    if not isinstance(requested_date, datetime):
        raise TypeError("`date` must be a datetime.datetime instance.")

    units = str(ds["time"].attrs.get("units", ""))
    match = re.fullmatch(
        r"(months|days) since (\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}(?::\d{2})?))?",
        units.strip(),
        flags=re.IGNORECASE,
    )
    if match is None:
        raise ValueError(
            f"Cannot select a date from {path}: unsupported time units {units!r}."
        )

    origin_text = match.group(2)
    if match.group(3):
        origin_text += f" {match.group(3)}"
    origin = datetime.fromisoformat(origin_text)
    requested_day = datetime(
        requested_date.year,
        requested_date.month,
        requested_date.day,
    )
    if match.group(1).lower() == "months":
        offset = (requested_day.year - origin.year) * 12 + (
            requested_day.month - origin.month
        )
    else:
        offset = (requested_day - origin).days

    values = np.asarray(ds["time"].values, dtype=float)
    matches = np.flatnonzero(np.isclose(values, offset, rtol=0, atol=1e-6))
    if len(matches) != 1:
        raise ValueError(f"Date {requested_date:%Y-%m-%d} is not available in {path}.")
    return int(matches[0])


def _read_molecular_weight(
    ds: xr.Dataset,
    variables: list[str],
    path: Path,
) -> float | None:
    """Return the molar mass (g/mol) stored on the selected CAMS variables."""
    weights = set()
    for variable in variables:
        value = ds[variable].attrs.get("molecular_weight")
        if value is None:
            continue
        unit = str(ds[variable].attrs.get("molecular_weight_units", "g mole-1"))
        if unit.replace(" ", "") not in {"gmole-1", "gmol-1", "g/mol", "g/mole"}:
            raise ValueError(
                f"CAMS variable {variable!r} of {path} has unsupported molecular"
                f" weight units {unit!r}; expected 'g mole-1'."
            )
        weights.add(float(value))
    if not weights:
        return None
    if len(weights) > 1:
        raise ValueError(
            f"The selected variables of {path} have different molecular weights:"
            f" {sorted(weights)}."
        )
    return weights.pop()


def _validate_flux_variable(da: xr.DataArray, variable: str) -> None:
    required_dims = {"time", "lat", "lon"}
    if not required_dims.issubset(da.dims):
        raise ValueError(
            f"CAMS variable {variable!r} must contain dimensions {required_dims}, "
            f"found {da.dims}."
        )
    unit = str(da.attrs.get("units", ""))
    normalized = unit.replace(" ", "")
    if normalized not in {"kgm-2s-1", "kg/m2/s"}:
        raise ValueError(
            f"CAMS variable {variable!r} has unsupported units {unit!r}; "
            f"expected {CAMS_FLUX_UNIT!r}."
        )


def select_cams_global_variable(nc_file: str | PathLike) -> str:
    """Select ``sum`` or the sole emission-flux field from a CAMS file."""
    path = Path(nc_file)
    if not path.is_file():
        raise FileNotFoundError(path)
    with xr.open_dataset(path, decode_times=False) as dataset:
        candidates = []
        for name, variable in dataset.data_vars.items():
            if not {"time", "lat", "lon"}.issubset(variable.dims):
                continue
            unit = str(variable.attrs.get("units", "")).replace(" ", "")
            if unit in {"kgm-2s-1", "kg/m2/s"}:
                candidates.append(name)

    if "sum" in candidates:
        return "sum"
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        f"Cannot select one emission variable from {path}: expected a 'sum' "
        "field or exactly one time/latitude/longitude field with supported "
        f"flux units, found {len(candidates)} candidates ({', '.join(candidates)})."
    )


class CAMSGlobal(Inventory):
    """A cropped CAMS-GLOB-ANT inventory for one substance and year.

    Parameters
    ----------
    nc_file:
        CAMS-GLOB-ANT NetCDF file containing one chemical species.
    variables:
        Sector variables to import. By default, all variables carrying a
        ``sector_name`` attribute are selected and the aggregate ``sum``
        variable is excluded to prevent double counting.
    bbox:
        Optional longitude/latitude bounding box ``(west, south, east, north)``.
        Every source cell intersecting the box is retained.
    substance:
        Optional species name. It is normally inferred from CAMS metadata.
    date:
        Optional :class:`datetime.datetime` selecting the applicable monthly
        value or exact daily value. Required for inputs that do not contain 12
        monthly time steps.

    Notes
    -----
    The emissions are stored in the standard emiproc
    :py:attr:`~emiproc.inventories.Inventory.gdf` in ``kg year-1`` per cell,
    and the monthly cycle is stored as regular emiproc temporal profiles. Every
    emiproc operator and exporter therefore works on this inventory, including
    :py:func:`~emiproc.exports.microhh.export_to_microhh`.

    :py:attr:`monthly_flux` keeps the fluxes exactly as they were read from the
    CAMS files, in ``kg m-2 s-1`` with dimensions ``(time, category, cell)``.
    It is provenance of the input file only: emiproc operators modify ``gdf``
    and the profiles, not ``monthly_flux``, so do not use it after the
    inventory has been transformed.

    To remove the emissions of an explicit point-source database that this
    inventory already contains, use
    :py:meth:`~emiproc.inventories.Inventory.subtract`, for CORSO together with
    :py:data:`~emiproc.inventories.corso.CORSO_TO_CAMS_CATEGORIES` and
    :py:data:`~emiproc.inventories.corso.CORSO_TO_CAMS_SUBSTANCES`.
    """

    grid: RegularGrid | RectilinearGrid
    monthly_flux: xr.DataArray
    category_descriptions: dict[str, str]
    #: Molar mass of the substance in g/mol, from the ``molecular_weight``
    #: attribute of the CAMS variables, or None when the file has none.
    molecular_weight: float | None

    def __init__(
        self,
        nc_file: PathLike,
        variables: list[str] | None = None,
        bbox: BoundingBox | None = None,
        substance: str | None = None,
        date: datetime | None = None,
    ) -> None:
        path = Path(nc_file)
        if not path.is_file():
            raise FileNotFoundError(path)

        self.name = f"CAMS_GLOBAL_{path.stem}"
        super().__init__()

        with xr.open_dataset(path, decode_times=False) as source_ds:
            if not {"time", "lat", "lon"}.issubset(source_ds.variables):
                raise ValueError(
                    "CAMS dataset must define time, lat, and lon variables."
                )

            self.year = _infer_year(source_ds, path)
            if date is None and source_ds.sizes["time"] != 12:
                raise ValueError(
                    "CAMS input must contain 12 monthly time steps when `date` "
                    f"is not provided, found {source_ds.sizes['time']}. Pass a "
                    "datetime with `date=` for daily inventories."
                )
            time_index = (
                _time_index_for_date(source_ds, path, date)
                if date is not None
                else None
            )

            if variables is None:
                selected = [
                    name
                    for name, da in source_ds.data_vars.items()
                    if name != "sum" and "sector_name" in da.attrs
                ]
                if not selected:
                    selected = [select_cams_global_variable(path)]
            else:
                selected = list(variables)
            if not selected:
                raise ValueError("No CAMS-GLOB-ANT sector variables were selected.")
            if "sum" in selected and len(selected) > 1:
                raise ValueError(
                    "The aggregate 'sum' variable cannot be selected together with "
                    "component sectors because that would double-count emissions."
                )
            missing = sorted(set(selected) - set(source_ds.data_vars))
            if missing:
                raise ValueError(f"Variables not found in CAMS dataset: {missing}")

            for variable in selected:
                _validate_flux_variable(source_ds[variable], variable)

            self.source_substance_name = substance or _infer_substance(
                source_ds, selected, path
            )
            self.substance_name = _canonical_substance(self.source_substance_name)
            self.selected_variables = list(selected)
            self.molecular_weight = _read_molecular_weight(source_ds, selected, path)

            ds = source_ds[selected]
            if time_index is not None:
                ds = ds.isel(time=[time_index])
            if bbox is not None:
                west, south, east, north = bbox
                if west > east:
                    raise ValueError(
                        "Dateline-crossing bounding boxes are not supported."
                    )
                lon_step = float(np.abs(np.diff(source_ds["lon"].values)).max())
                lat_step = float(np.abs(np.diff(source_ds["lat"].values)).max())
                ds = ds.sel(
                    lon=slice(west - lon_step, east + lon_step),
                    lat=slice(south - lat_step, north + lat_step),
                )
            ds = ds.load()

            if ds.sizes["lon"] == 0 or ds.sizes["lat"] == 0:
                raise ValueError(
                    "The requested bounding box does not intersect the data."
                )

            try:
                self.grid = RegularGrid.from_centers(
                    x_centers=ds["lon"].values,
                    y_centers=ds["lat"].values,
                    name="CAMS-GLOBAL",
                    crs=WGS84,
                    # Nominally regular coordinates are commonly float32.
                    rounding=4,
                )
            except ValueError:
                self.grid = RectilinearGrid(
                    x_centers=ds["lon"].values,
                    y_centers=ds["lat"].values,
                    name="CAMS-GLOBAL",
                    crs=WGS84,
                )
            self.category_descriptions = {
                variable: str(ds[variable].attrs.get("sector_name", variable))
                for variable in selected
            }

            if date is None:
                interval_starts = pd.date_range(
                    f"{self.year}-01-01", periods=13, freq="MS"
                )
                time_coordinates = (
                    interval_starts[:-1]
                    + (interval_starts[1:].values - interval_starts[:-1].values) / 2
                )
            else:
                time_coordinates = pd.DatetimeIndex([date])

            monthly = xr.concat(
                [ds[var].expand_dims(category=[var]) for var in selected],
                dim="category",
            ).assign_coords(time=time_coordinates)
            monthly.attrs = {
                "long_name": f"monthly mean {self.substance_name} emission flux",
                "units": CAMS_FLUX_UNIT,
            }
            self.monthly_flux = (
                monthly.transpose("time", "category", "lon", "lat")
                .stack(cell=("lon", "lat"))
                .reset_index("cell")
                .drop_vars(["lon", "lat"])
                .assign_coords(cell=np.arange(len(self.grid)))
            )

        self._rebuild_derived_data()

    def _rebuild_derived_data(self) -> None:
        """Rebuild standard inventory data from authoritative monthly fluxes."""
        source_areas = np.asarray(self.grid.cell_areas)
        annual_mean = self.monthly_flux.astype(np.float64).mean("time")
        categories = self.monthly_flux["category"].values.astype(str)
        self.gdf = gpd.GeoDataFrame(
            {
                (category, self.substance_name): (
                    annual_mean.sel(category=category).values
                    * SEC_PER_YR
                    * source_areas
                )
                for category in categories
            },
            geometry=self.grid.gdf.geometry,
            crs=self.grid.crs,
        )
        self.gdfs = {}

        if self.monthly_flux.sizes["time"] != 12:
            self.t_profiles_groups = None
            self.t_profiles_indexes = None
            return

        # CAMS files are float32; compute the ratios in double precision so
        # that the profiles reproduce the input fluxes to float64 accuracy.
        ratios_da = (
            self.monthly_flux.astype(np.float64)
            .rename({"time": "ratio"})
            .expand_dims(substance=[self.substance_name])
        )
        ratios_da = ratios_da / ratios_da.sum("ratio")
        ratios, indexes = ratios_dataarray_to_profiles(ratios_da.fillna(0.0))
        self.set_profiles(
            CompositeTemporalProfiles.from_ratios(
                ratios, types=[MounthsProfile], rescale=True
            ),
            indexes,
        )


def _validate_summation_compatibility(
    reference: CAMSGlobal,
    other: CAMSGlobal,
    other_file: Path,
) -> None:
    """Ensure two selected CAMS inventories describe the same time interval."""
    errors = []
    if reference.year != other.year:
        errors.append(f"year {other.year} != {reference.year}")
    if not np.array_equal(
        reference.monthly_flux["time"].values,
        other.monthly_flux["time"].values,
    ):
        errors.append("time coordinates differ")
    if errors:
        raise ValueError(
            f"Cannot sum CAMS inventory {other_file}: " + "; ".join(errors) + "."
        )


def _grids_match(reference: CAMSGlobal, other: CAMSGlobal) -> bool:
    """Return whether two source grids have identical cells and ordering."""
    return (
        reference.grid.crs == other.grid.crs
        and reference.grid.shape == other.grid.shape
        and np.allclose(reference.grid.lon_bounds, other.grid.lon_bounds)
        and np.allclose(reference.grid.lat_bounds, other.grid.lat_bounds)
    )


def _flux_on_grid(source: CAMSGlobal, target: CAMSGlobal) -> np.ndarray:
    """Return the ``(time, category, cell)`` fluxes of ``source`` on the grid of
    ``target``, conservatively remapped when the grids differ."""
    values = source.monthly_flux.values.astype(np.float64)
    if _grids_match(target, source):
        return values

    from emiproc.regrid import get_weights_mapping, weights_remap

    source_shapes = source.grid.gdf.geometry.to_crs(WGS84_NSIDC).reset_index(drop=True)
    target_shapes = target.grid.gdf.geometry.to_crs(WGS84_NSIDC).reset_index(drop=True)
    source_areas = source_shapes.area.to_numpy()
    target_areas = target_shapes.area.to_numpy()
    mapping = get_weights_mapping(
        None, source_shapes, target_shapes, loop_over_inv_objects=False
    )
    n_time, n_category, _ = values.shape
    remapped = np.empty((n_time, n_category, len(target.grid)), dtype=np.float64)
    for time_index in range(n_time):
        for category_index in range(n_category):
            rate = weights_remap(
                mapping,
                values[time_index, category_index] * source_areas,
                len(target.grid),
            )
            remapped[time_index, category_index] = rate / target_areas
    return remapped


def _file_species(path: Path) -> str | None:
    """Return the species part of a CAMS file name, ex. ``propene``."""
    match = re.match(
        r"CAMS-GLOB-[A-Z]+_v[^_]+_(.+)_\d{4}\.nc$", path.name, flags=re.IGNORECASE
    )
    return None if match is None else match.group(1)


def _resolve_lumping_weights(
    paths: list[Path],
    lumping_weights: LumpingWeights,
) -> list[float]:
    """Return the lumping weight of each file, in the order of ``paths``."""
    if not isinstance(lumping_weights, Mapping):
        weights = [float(weight) for weight in lumping_weights]
        if len(weights) != len(paths):
            raise ValueError(
                f"Got {len(weights)} lumping weights for {len(paths)} files. Pass"
                " one weight per file, in the order of the files, or a mapping"
                " from the species name (ex. 'propene') to its weight."
            )
        return weights

    weights = []
    for path in paths:
        keys = [str(path), path.name, path.stem, _file_species(path)]
        key = next((key for key in keys if key in lumping_weights), None)
        if key is None:
            raise ValueError(
                f"No lumping weight given for {path}. The keys of"
                " `lumping_weights` must be the species name (ex. 'propene'),"
                " the file name or the file path."
            )
        weights.append(float(lumping_weights[key]))
    return weights


def read_cams_global(
    nc_files: CAMSFiles,
    variables: list[str] | None = None,
    bbox: BoundingBox | None = None,
    substance: str | None = None,
    date: datetime | None = None,
    lumping_weights: LumpingWeights | None = None,
    lumped_molecular_weight: float | None = None,
    molecular_weight: float | None = None,
) -> CAMSGlobal:
    """Read one or several CAMS-GLOB files as a single inventory.

    A single path behaves exactly like :py:class:`CAMSGlobal`, unless
    ``molecular_weight`` or ``lumping_weights`` is given.

    Several paths are summed **per sector**: each file is read with its sector
    variables, and the result holds the union of the sectors, a sector missing
    in a file counting as zero. For example the two CO2 files
    (``co2-excl-short`` and ``co2-short-cycle``) give one CO2 inventory with
    the sectors ``ene``, ``ind``, ..., so that point sources can still be
    subtracted per sector. A file without sector variables (ex. CAMS-GLOB-BIO,
    ``emiss_bio``) contributes its single variable as its own category. Files
    on different grids are conservatively remapped onto the finest of the
    input grids before being summed.

    :arg nc_files: One path, or a sequence of paths, to CAMS-GLOB files.
    :arg variables: Sector variables to import, only for a single file.
    :arg bbox: Optional ``(west, south, east, north)`` bounding box in WGS84.
    :arg substance: Optional species name, normally inferred from the metadata.
        Several files must describe the same substance, otherwise it must be
        given (ex. ``"VOCs"`` for lumped VOC species).
    :arg date: Selects the matching month of a monthly inventory, or the exact
        day of a daily one. It must be given for inputs that do not contain 12
        monthly time steps.
    :arg lumping_weights: Optional molar weights to lump the files into one
        surrogate species. Each file is converted to moles with the
        ``molecular_weight`` attribute of its variables, multiplied by its
        weight and summed, and the sum is converted back to mass with
        ``lumped_molecular_weight``. Either one weight per file, in the order
        of ``nc_files``, or a mapping from the species of the file name
        (ex. ``"propene"`` for ``CAMS-GLOB-ANT_v6.2_propene_2023.nc``), the
        file name or the file path to its weight. Without weights the files
        are summed by mass.
    :arg lumped_molecular_weight: Molar mass (g/mol) of the lumped species.
        By default the molar mass of the file with a weight of exactly 1 is
        used, which is the reference species when the weights are relative
        rate constants.
    :arg molecular_weight: Optional molar mass (g/mol) in which the emissions
        are to be expressed. Each file is converted from the molar mass given
        by the ``molecular_weight`` attribute of its variables, which conserves
        the moles. CAMS-GLOB-ANT gives NOx as NO (30 g/mol), so
        ``molecular_weight=46`` converts it to NO2 equivalent mass, the
        convention of the CORSO point sources. Files without the attribute
        (ex. CAMS-GLOB-SHIP) are assumed to be expressed with that molar mass
        already: they are not changed and a warning is logged. Not to be
        combined with ``lumping_weights``, use ``lumped_molecular_weight``.

    :return: The inventory holding the summed emissions. Its
        ``molecular_weight`` is the one requested or, without conversion, the
        one the files agree on (None when they disagree or give none).
    """
    if lumped_molecular_weight is not None and lumping_weights is None:
        raise ValueError("`lumped_molecular_weight` requires `lumping_weights`.")
    if molecular_weight is not None and lumping_weights is not None:
        raise ValueError(
            "`molecular_weight` cannot be combined with `lumping_weights`. Use"
            " `lumped_molecular_weight` for the molar mass of the lumped species."
        )
    single = isinstance(nc_files, (str, PathLike))
    paths = [Path(nc_files)] if single else [Path(path) for path in nc_files]
    if not paths:
        raise ValueError("At least one CAMS inventory file must be provided.")
    if variables is not None and not single:
        raise ValueError(
            "`variables` can only be given for a single file. Several files are"
            " summed over all their sectors."
        )

    inventories = [
        CAMSGlobal(path, variables=variables, bbox=bbox, substance=substance, date=date)
        for path in paths
    ]
    if single and lumping_weights is None and molecular_weight is None:
        return inventories[0]
    for path, inventory in zip(paths[1:], inventories[1:]):
        _validate_summation_compatibility(inventories[0], inventory, path)

    if substance is not None:
        substance_name = _canonical_substance(substance)
    else:
        names = sorted({inventory.substance_name for inventory in inventories})
        if len(names) != 1:
            raise ValueError(
                f"Cannot sum CAMS files of different substances {names}. Pass"
                " `substance=` when the files intentionally form one aggregate"
                " substance (ex. 'VOCs')."
            )
        substance_name = names[0]

    # Scale factor of each file applied before summation: 1 for a sum by mass,
    # kg -> mol -> kg of another molar mass for a change of the mass basis,
    # or kg -> mol -> weighted mol -> kg of the lumped species.
    converted_files = 0
    if lumping_weights is None and molecular_weight is None:
        weights = None
        scale_factors = [1.0] * len(inventories)
        # The molar mass the files agree on. A sum by mass of different
        # species has none, and files without the attribute do not tell.
        stated = {
            inventory.molecular_weight
            for inventory in inventories
            if inventory.molecular_weight is not None
        }
        molecular_weight = stated.pop() if len(stated) == 1 else None
    elif lumping_weights is None:
        weights = None
        scale_factors = []
        for path, inventory in zip(paths, inventories):
            if inventory.molecular_weight is None:
                logger.warning(
                    "%s has no 'molecular_weight' attribute, it is assumed to be"
                    " expressed with %g g/mol already and is not converted.",
                    path.name,
                    molecular_weight,
                )
                scale_factors.append(1.0)
                continue
            scale_factors.append(molecular_weight / inventory.molecular_weight)
            converted_files += scale_factors[-1] != 1.0
    else:
        weights = _resolve_lumping_weights(paths, lumping_weights)
        missing = [
            str(path)
            for path, inventory in zip(paths, inventories)
            if inventory.molecular_weight is None
        ]
        if missing:
            raise ValueError(
                "Lumping by moles needs the 'molecular_weight' attribute of the"
                " CAMS variables, which is missing in: " + ", ".join(missing)
            )
        if lumped_molecular_weight is None:
            reference_weights = {
                inventory.molecular_weight
                for weight, inventory in zip(weights, inventories)
                if weight == 1.0
            }
            if len(reference_weights) != 1:
                raise ValueError(
                    "Cannot infer the molar mass of the lumped species, as not"
                    " exactly one species has a lumping weight of 1. Pass"
                    " `lumped_molecular_weight=` (g/mol)."
                )
            lumped_molecular_weight = reference_weights.pop()
        molecular_weight = lumped_molecular_weight
        scale_factors = [
            weight * lumped_molecular_weight / inventory.molecular_weight
            for weight, inventory in zip(weights, inventories)
        ]

    reference = min(
        inventories,
        key=lambda inventory: float(np.median(inventory.grid.cell_areas)),
    )
    categories: list[str] = []
    descriptions: dict[str, str] = {}
    for inventory in inventories:
        for category in inventory.monthly_flux["category"].values.astype(str):
            if category not in categories:
                categories.append(category)
                descriptions[category] = inventory.category_descriptions.get(
                    category, category
                )
    position = {category: index for index, category in enumerate(categories)}

    summed = np.zeros(
        (reference.monthly_flux.sizes["time"], len(categories), len(reference.grid)),
        dtype=np.float64,
    )
    remapped_files = 0
    for inventory, scale_factor in zip(inventories, scale_factors):
        if not _grids_match(reference, inventory):
            remapped_files += 1
        values = _flux_on_grid(inventory, reference)
        for index, category in enumerate(
            inventory.monthly_flux["category"].values.astype(str)
        ):
            summed[:, position[category]] += scale_factor * values[:, index]

    reference.monthly_flux = xr.DataArray(
        summed,
        dims=("time", "category", "cell"),
        coords={
            "time": reference.monthly_flux["time"].values,
            "category": categories,
            "cell": reference.monthly_flux["cell"].values,
        },
        attrs={
            "long_name": f"summed {substance_name} emission flux",
            "units": CAMS_FLUX_UNIT,
            "summed_input_files": len(paths),
        },
    )
    reference.substance_name = substance_name
    reference.category_descriptions = descriptions
    reference.molecular_weight = molecular_weight
    reference.name = f"CAMS_GLOBAL_{substance_name}_{len(paths)}_FILES"
    reference.source_files = [str(path) for path in paths]
    if weights is None:
        reference.history.append(f"Summed {len(paths)} CAMS files per sector")
        if converted_files:
            reference.history.append(
                f"Converted {converted_files} CAMS files to {molecular_weight:g}"
                " g/mol equivalent mass"
            )
    else:
        reference.monthly_flux.attrs.update(
            {"molecular_weight": lumped_molecular_weight, "lumped_by_moles": 1}
        )
        reference.history.append(
            f"Lumped {len(paths)} CAMS files per sector by moles with weights,"
            f" as {lumped_molecular_weight:g} g/mol"
        )
    if remapped_files:
        reference.history.append(
            f"Conservatively remapped {remapped_files} input files to the finest"
            " CAMS source grid before summation"
        )

    reference._rebuild_derived_data()
    return reference


__all__ = [
    "CAMSFile",
    "CAMSFiles",
    "CAMSGlobal",
    "CAMS_FLUX_UNIT",
    "LumpingWeights",
    "SUBSTANCE_ALIASES",
    "read_cams_global",
    "select_cams_global_variable",
]
