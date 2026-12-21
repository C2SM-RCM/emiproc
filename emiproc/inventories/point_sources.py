"""Inventories made of individually identified point sources."""

from __future__ import annotations

import difflib
from collections.abc import Hashable, Mapping, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd

from emiproc.grids import WGS84
from emiproc.inventories import Inventory, Substance

#: Columns that :py:attr:`PointSourceInventory.sources` always holds.
SOURCE_COLUMNS = ["name", "category", "longitude", "latitude"]

_SCALING_COLUMNS = [
    "plant",
    "ids",
    "substance",
    "factor",
    "original_t",
    "target_t",
    "energy_mwh",
    "intensity_t_per_mwh",
]


def _normalize_name(name: object) -> str:
    return " ".join(str(name).split()).casefold()


class PointSourceInventory(Inventory):
    """An inventory of point sources that each keep their identity.

    Point sources are stored like in any inventory, one
    :py:class:`geopandas.GeoDataFrame` per category in
    :py:attr:`~emiproc.inventories.Inventory.gdfs`, with the emissions in
    ``kg/y``. In addition, the **index** of those tables holds the ID of each
    source, and :py:attr:`sources` describes every source (name, category,
    coordinates and reader specific metadata). This allows individual sources,
    for example one power plant made of several units, to be selected with
    :py:meth:`select` and scaled with :py:meth:`scale_plant`.

    Subclasses read their data and call :py:meth:`_set_point_sources`.

    The source metadata only exists on the inventory as read: emiproc
    operators (cropping, regridding, grouping, ...) return copies without it,
    on which :py:meth:`select`, :py:meth:`scale_plant`, :py:meth:`factor_of`
    and :py:meth:`unscaled` raise. Scale the sources before applying operators.
    """

    #: One row per source, indexed by the source ID, with at least the columns
    #: ``name``, ``category``, ``longitude`` and ``latitude``.
    sources: pd.DataFrame
    #: One row per scaled plant, see :py:meth:`scale_plant`.
    scaling: pd.DataFrame

    def _set_point_sources(
        self,
        sources: pd.DataFrame,
        emissions: pd.DataFrame,
        crs: int | str = WGS84,
    ) -> None:
        """Create the point sources of the inventory.

        :arg sources: One row per source, indexed by a unique source ID, with
            the columns ``name``, ``category``, ``longitude`` and ``latitude``
            plus any metadata to keep.
        :arg emissions: The emissions in ``kg/y``, with the same index as
            ``sources`` and one column per substance.
        :arg crs: The CRS of the coordinates.
        """
        missing = set(SOURCE_COLUMNS) - set(sources.columns)
        if missing:
            raise ValueError(f"`sources` is missing the columns {sorted(missing)}.")
        if not sources.index.is_unique:
            duplicated = sources.index[sources.index.duplicated()].unique().tolist()
            raise ValueError(f"The source IDs are not unique: {duplicated}.")
        if not emissions.index.equals(sources.index):
            raise ValueError("`emissions` and `sources` must have the same index.")

        self.sources = sources.copy()
        self._crs = crs
        self._original_emissions = emissions.astype(float).copy()
        self._factors = pd.DataFrame(
            1.0, index=emissions.index, columns=emissions.columns
        )
        self.scaling = pd.DataFrame(columns=_SCALING_COLUMNS)
        self.gdf = None
        self._build_gdfs()

    def _build_gdfs(self) -> None:
        """Rebuild the gdfs from the original emissions and the factors."""
        emissions = self._original_emissions * self._factors
        self.gdfs = {}
        for category, group in self.sources.groupby("category", sort=True):
            self.gdfs[str(category)] = gpd.GeoDataFrame(
                emissions.loc[group.index],
                geometry=gpd.points_from_xy(
                    group["longitude"].astype(float), group["latitude"].astype(float)
                ),
                crs=self._crs,
            )

    def _check_point_metadata(self) -> None:
        if not hasattr(self, "_factors"):
            raise RuntimeError(
                f"The point-source metadata of {self} is only available on the"
                " inventory as read, not on the result of an emiproc operator;"
                " scale the sources before applying operators."
            )

    def _on_factors_changed(self) -> None:
        """Called after the factors changed. Subclasses may update derived data."""

    def _copy_point_metadata(self, inv: PointSourceInventory) -> None:
        """Copy the point-source metadata onto ``inv``. Subclasses may extend it."""
        inv.sources = self.sources.copy()
        inv._crs = self._crs
        inv._original_emissions = self._original_emissions.copy()
        inv._factors = self._factors.copy()
        inv.scaling = self.scaling.copy()

    def select(self, plant: Hashable | Sequence[Hashable]) -> list:
        """Return the IDs of the sources of a plant.

        :arg plant: A plant name, which selects every source with that name
            (ignoring case and surrounding spaces), or the ID of a source, or a
            list of source IDs.

        :return: The IDs of the selected sources.
        """
        self._check_point_metadata()
        if isinstance(plant, (list, tuple, set, pd.Index, np.ndarray)):
            ids = list(plant)
            unknown = [
                source_id for source_id in ids if source_id not in self.sources.index
            ]
            if unknown:
                raise KeyError(f"Unknown source IDs {unknown} in {self}.")
            if not ids:
                raise ValueError("No source ID given.")
            return ids

        if isinstance(plant, str):
            names = self.sources["name"].map(_normalize_name)
            mask = names == _normalize_name(plant)
            if mask.any():
                return self.sources.index[mask].tolist()
        if plant in self.sources.index:
            return [plant]

        known = sorted(set(self.sources["name"].dropna().astype(str)))
        suggestions = difflib.get_close_matches(str(plant), known, n=5, cutoff=0.5)
        message = f"No source named or with the ID {plant!r} in {self}."
        if suggestions:
            message += f" Did you mean one of {suggestions}?"
        raise KeyError(message)

    def scale_plant(
        self,
        plant: Hashable | Sequence[Hashable],
        factor: float | Mapping[Substance, float] | None = None,
        observed: float | None = None,
        substance: Substance = "CO2",
        energy_mwh: float | None = None,
    ) -> float:
        """Scale the emissions of one plant, for example to match observations.

        Exactly one of ``factor`` and ``observed`` must be given. The scaling
        is always applied to the original emissions, so calling this method
        again for the same plant replaces the previous scaling instead of
        compounding it.

        :arg plant: The plant to scale, see :py:meth:`select`.
        :arg factor: A factor applied to all substances of the plant, or a
            mapping from substances to factors (substances not given keep 1).
        :arg observed: The observed yearly emission of ``substance`` of the
            plant in **tonnes per year**, for example its reported CO2. The
            factor that reproduces it, summed over the sources of the plant, is
            applied to **all** substances, which keeps their ratios.
        :arg substance: The substance ``observed`` refers to.
        :arg energy_mwh: Optional yearly energy production of the plant in
            MWh. It is only used to report the emission intensity in t/MWh in
            :py:attr:`scaling`, as a plausibility check.

        :return: The factor applied to ``substance``.
        """
        ids = self.select(plant)
        if (factor is None) == (observed is None):
            raise ValueError("Give exactly one of `factor` and `observed`.")
        substances = list(self._original_emissions.columns)
        if substance not in substances:
            raise ValueError(f"{substance!r} is not in {self}: {substances}.")

        original_t = float(self._original_emissions.loc[ids, substance].sum()) / 1e3
        if observed is not None:
            if original_t <= 0:
                raise ValueError(
                    f"The plant {plant!r} has no {substance} emissions, so it"
                    " cannot be scaled to an observation."
                )
            factors = {sub: float(observed) / original_t for sub in substances}
        elif isinstance(factor, Mapping):
            unknown = set(factor) - set(substances)
            if unknown:
                raise ValueError(f"Unknown substances {sorted(unknown)} in `factor`.")
            factors = {sub: float(factor.get(sub, 1.0)) for sub in substances}
        else:
            factors = {sub: float(factor) for sub in substances}
        if any(value < 0 for value in factors.values()):
            raise ValueError(f"Scaling factors must not be negative: {factors}.")

        for sub, value in factors.items():
            self._factors.loc[ids, sub] = value
        self._build_gdfs()
        self._on_factors_changed()

        target_t = original_t * factors[substance]
        label = plant if isinstance(plant, str) else ",".join(map(str, ids))
        record = {
            "plant": label,
            "ids": ids,
            "substance": substance,
            "factor": factors[substance],
            "original_t": original_t,
            "target_t": target_t,
            "energy_mwh": energy_mwh,
            "intensity_t_per_mwh": (target_t / energy_mwh if energy_mwh else np.nan),
        }
        if energy_mwh:
            self.logger.info(
                f"{label}: {target_t:.6g} t {substance} for {energy_mwh:.6g} MWh,"
                f" {record['intensity_t_per_mwh']:.4g} t/MWh."
            )
        # The scaling is absolute, so a plant keeps only its latest record.
        kept = self.scaling[self.scaling["plant"] != label]
        new = pd.DataFrame([record], columns=_SCALING_COLUMNS)
        self.scaling = new if kept.empty else pd.concat([kept, new], ignore_index=True)
        self.history.append(
            f"Scaled {label} ({len(ids)} sources) by {factors[substance]:.6g}"
            f" ({substance}: {original_t:.6g} t/y -> {target_t:.6g} t/y)"
        )
        return factors[substance]

    def factor_of(self, source_id: Hashable, substance: Substance) -> float:
        """Return the scaling factor of one source and substance (1 if unscaled)."""
        self._check_point_metadata()
        if source_id not in self._factors.index:
            raise KeyError(f"Unknown source ID {source_id!r} in {self}.")
        if substance not in self._factors.columns:
            return 1.0
        return float(self._factors.at[source_id, substance])

    def unscaled(self) -> PointSourceInventory:
        """Return a copy of the inventory with the original emissions."""
        self._check_point_metadata()
        inv = self.copy()
        inv.name = self.name
        self._copy_point_metadata(inv)
        inv._factors.loc[:, :] = 1.0
        inv.scaling = pd.DataFrame(columns=_SCALING_COLUMNS)
        inv._build_gdfs()
        inv._on_factors_changed()
        inv.history.append(f"Unscaled copy of {self}")
        return inv
