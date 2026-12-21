"""Read and process the CORSO point-source emissions database."""

from __future__ import annotations

import copy as copy_module
from collections.abc import Hashable, Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Optional, TypeAlias

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from shapely.geometry import Point

from emiproc.grids import WGS84
from emiproc.inventories.point_sources import PointSourceInventory
from emiproc.profiles.temporal.composite import CompositeTemporalProfiles
from emiproc.profiles.temporal.profiles import (
    DailyProfile,
    MounthsProfile,
    WeeklyProfile,
)
from emiproc.profiles.vertical_profiles import VerticalProfiles
from emiproc.utils.constants import DAY_PER_YR, SEC_PER_YR

#: Height of each layer of the CORSO vertical profiles, in metres.
CORSO_VERTICAL_LAYER_HEIGHT = 100.0

#: Conversion from the CORSO catalogue unit (kt/y) to the emiproc unit (kg/y).
KTY_TO_KG_PER_YEAR = 1e6


DateValue: TypeAlias = str | date | datetime | np.datetime64 | pd.Timestamp
DateValues: TypeAlias = Iterable[DateValue]


def interp_monthly_values(
    monthly_values: npt.ArrayLike,
    requested_date: datetime | pd.Timestamp,
) -> float:
    """Interpolate monthly profile values to a requested date.

    Monthly values are treated as valid at approximately the middle of each
    month and are extended cyclically across the year boundary.

    Args:
        monthly_values: Values for January through December, in that order.
        requested_date: Date and time at which to interpolate the profile.

    Returns:
        The linearly interpolated profile value.
    """
    # Approximate center day-of-year for each month
    month_centers = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])

    # Make values cyclic.
    days = np.concatenate(
        ([month_centers[-1] - 365], month_centers, [month_centers[0] + 365])
    )
    monthly_array = np.asarray(monthly_values)
    values = np.concatenate(([monthly_array[-1]], monthly_array, [monthly_array[0]]))

    # Compute fractional day of year.
    day_of_year = requested_date.timetuple().tm_yday + (
        requested_date.hour / 24.0
        + requested_date.minute / 1440.0
        + requested_date.second / 86400.0
    )

    # Perform linear interpolation
    return float(np.interp(day_of_year, days, values))


class CorsoEmissions:
    """Generate MicroHH emissions from the CORSO database.

    Args:
        csv_path: Directory containing the CORSO point-source CSV files.
        read_short_name: Whether to read the short name column.
    """

    def __init__(self, csv_path: str | Path, read_short_name: bool = True) -> None:
        csv_directory = Path(csv_path)

        def read_csv(csv_file: str, drop_last_col: bool = False) -> pd.DataFrame:
            """Read one of the semicolon-delimited CORSO files.

            Args:
                csv_file: Name of the file within ``csv_path``.
                drop_last_col: Whether to remove the final column.

            Returns:
                The parsed file contents.
            """
            # Parse CSV with Pandas.
            df = pd.read_csv(
                csv_directory / csv_file,
                sep=";",
                header=0,
                index_col=0,
            )
            return df.iloc[:, :-1] if drop_last_col else df

        # Read hour/week/month and vertical profiles.
        self.df_hour = read_csv("corso_ps_hourly_profiles_v2.0.csv", True)
        self.df_week = read_csv("corso_ps_weekly_profiles_v2.0.csv", True)
        self.df_month = read_csv("corso_ps_monthly_profiles_v2.0.csv", True)
        self.df_vert = read_csv("corso_ps_vertical_profiles_v2.0.csv", True)

        # Read emissions.
        if (
            Path(csv_directory / "corso_ps_catalogue_v2.0_with_short_name.csv").exists()
            and read_short_name
        ):
            self.df_emiss = read_csv("corso_ps_catalogue_v2.0_with_short_name.csv")
        else:
            self.df_emiss = read_csv("corso_ps_catalogue_v2.0.csv")

    def filter_emissions(
        self,
        lon_min: float,
        lon_max: float,
        lat_min: float,
        lat_max: float,
        min_emission: Optional[float] = None,
    ) -> None:
        """Filter the emission catalogue to an open longitude/latitude box.

        Args:
            lon_min: Exclusive lower longitude bound.
            lon_max: Exclusive upper longitude bound.
            lat_min: Exclusive lower latitude bound.
            lat_max: Exclusive upper latitude bound.
            min_emission: Minimal emission required to be imported in kt per year.
        """
        if min_emission is not None:
            emissions = self.df_emiss["co2_kty"]
            plant_emissions = emissions.groupby(self.df_emiss["plant_name"]).transform(
                "sum"
            )
            emission_mask = emissions.ge(min_emission) | plant_emissions.ge(
                min_emission
            )
        lat = self.df_emiss.latitude
        lon = self.df_emiss.longitude

        inside_lat = (lat > lat_min) & (lat < lat_max)
        if lon_min < lon_max:
            mask = (lon > lon_min) & (lon < lon_max) & inside_lat
        else:
            # The box crosses the dateline.
            mask = ((lon > lon_min) | (lon < lon_max)) & inside_lat
        if min_emission is not None:
            mask &= emission_mask

        self.df_emiss = self.df_emiss[mask]

    def get_dataset(self) -> xr.Dataset:
        """This methods returns the raw Corso emission database as dataset.

        Return:
            Dataset with corso emissions
        """
        # return xr.Dataset.from_dataframe(self.df_emiss)
        return self.df_emiss.to_xarray()

    def get_emission_tser(
        self,
        emission_id: Hashable,
        specie: str,
        dates: DateValues,
        interpolate_month: bool = True,
    ) -> npt.NDArray[np.float64]:
        """Calculate an emission time series.

        Args:
            emission_id: Catalogue index identifying the point source.
            specie: Species prefix used by the catalogue's ``*_kty`` column.
            dates: Dates and times for which to calculate emissions, in local
                standard time (no daylight saving time), as the CORSO
                temporal profiles are defined in local time.
            interpolate_month: Whether to interpolate monthly profile values.

        Returns:
            Emission rates in kilograms per second, one per requested date.
        """
        # Cast dates to `datetime` format.
        converted_dates = pd.to_datetime(list(dates))

        emission = np.zeros(len(converted_dates), dtype=np.float64)
        for i, requested_date in enumerate(converted_dates):
            emission[i] = self.get_emission(
                emission_id,
                specie,
                requested_date,
                interpolate_month,
            )

        return emission

    def get_emission(
        self,
        emission_id: Hashable,
        specie: str,
        requested_date: datetime | pd.Timestamp,
        interpolate_month: bool = True,
    ) -> float:
        """Calculate a source's emission rate at a requested date and time.

        Args:
            emission_id: Catalogue index identifying the point source.
            specie: Species prefix used by the catalogue's ``*_kty`` column.
            requested_date: Full-hour date and time for the calculation, in
                local standard time (no daylight saving time). The CORSO
                hourly, weekly and monthly profiles are defined in local time,
                so convert UTC model times first (UTC + local offset).
            interpolate_month: Whether to interpolate monthly profile values.

        Returns:
            The emission rate in kilograms per second.

        Raises:
            ValueError: If ``requested_date`` is not exactly on a full hour.
        """
        # Only full hours are supported for now to avoid interpolations.
        if not (
            requested_date.minute == 0
            and requested_date.second == 0
            and requested_date.microsecond == 0
        ):
            raise ValueError("Only full hours are supported for now")

        # Month, weekday, and hour as integers.
        # 0 = January and 0 = Monday, 0 = 00:00 local time (CORSO README:
        # hourly factors are expressed in local time).
        index_month = requested_date.month - 1
        index_day = requested_date.weekday()
        index_hour = requested_date.hour

        # Filter Dataframe on emission ID.
        dfs = self.df_emiss.loc[emission_id]

        # Get time profile IDs.
        id_month = dfs["ID_MonthFact"]
        id_week = dfs["ID_WeekFact"]
        id_hour = dfs["ID_HourFact"]

        # Get time profiles as Numpy arrays with floats.
        def get_prof(
            df: pd.DataFrame,
            profile_id: Hashable,
        ) -> npt.NDArray[np.float64]:
            return df[df.index == profile_id].values.astype(float).flatten()

        prof_month = get_prof(self.df_month, id_month)
        prof_week = get_prof(self.df_week, id_week)
        prof_hour = get_prof(self.df_hour, id_hour)

        # Total emission in kg per year.
        emiss_y = dfs[f"{specie}_kty"] * 10**6

        # Emission in kg / month.
        if interpolate_month:
            month_scale_fac = interp_monthly_values(prof_month, requested_date)
            emiss_m = emiss_y * month_scale_fac / 12.0
        else:
            emiss_m = emiss_y * prof_month[index_month] / 12.0

        # Emission in kg / day.
        days_per_month = DAY_PER_YR / 12
        emiss_d = emiss_m / days_per_month * prof_week[index_day]

        # Emission in kg / hour.
        emiss_h = emiss_d * prof_hour[index_hour] / 24.0

        # Check: OKAY!
        # print(emiss_h, emiss_y / 365.25 / 24)

        # Return emission in kg / second.
        return float(emiss_h / 3600)

    def get_profile(
        self,
        emission_id: Hashable,
    ) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.float64]]:
        """Get the vertical emission profile for a catalogue source.

        Args:
            emission_id: Catalogue index identifying the point source.

        Returns:
            Emission heights and corresponding vertical profile values.
        """
        # Filter Dataframe on emission ID.
        dfs = self.df_emiss.loc[emission_id]

        # Get time profile IDs.
        id_prof = dfs["ID_VertProf"]

        # Get time profiles as Numpy arrays with floats.
        def get_prof(
            df: pd.DataFrame,
            profile_id: Hashable,
        ) -> npt.NDArray[np.float64]:
            return df[df.index == profile_id].values.astype(float).flatten()

        # Emission heights.
        z = np.arange(0, 1501, 100)

        return z, get_prof(self.df_vert, id_prof)

    def save_sources_to_netcdf(
        self,
        output_path: str | Path,
        sum_nearby_same_name: bool = False,
        distance_threshold_m: float = 1000.0,
    ) -> xr.Dataset:
        """Save the CORSO point-source catalogue as a NetCDF file.

        Emission columns ending in ``_kty`` are converted from kilotonnes per
        year to kilograms per second. If requested, sources with the same plant
        name are grouped when all sources in a group are less than the
        specified distance apart. Their emissions are summed and their
        coordinates are averaged.

        Args:
            output_path: Path of the NetCDF file to create.
            sum_nearby_same_name: Combine nearby sources sharing a plant name.
            distance_threshold_m: Maximum separation within a combined group.

        Returns:
            The dataset written to ``output_path``.
        """
        if distance_threshold_m <= 0:
            raise ValueError("distance_threshold_m must be greater than zero")

        sources = self.df_emiss.reset_index().copy()
        id_column = sources.columns[0]
        if id_column == "ID":
            sources[id_column] = sources[id_column].astype(str).str.zfill(5)
        emission_columns = [
            column for column in sources.columns if column.lower().endswith("_kty")
        ]
        required_columns = {"plant_name", "longitude", "latitude"}
        missing_columns = required_columns.difference(sources.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"CORSO catalogue is missing required columns: {missing}")
        if not emission_columns:
            raise ValueError("CORSO catalogue contains no '*_kty' emission columns")

        if sum_nearby_same_name:
            sources = self._sum_nearby_sources(
                sources,
                emission_columns,
                distance_threshold_m,
            )

        conversion_factor = KTY_TO_KG_PER_YEAR / SEC_PER_YR

        data_vars = {}
        for column in sources.columns:
            if column in emission_columns:
                species = column[:-4]
                values = sources[column].astype(float).to_numpy() * conversion_factor
                data_vars[species] = ("source", values)
            else:
                values = sources[column].to_numpy()
                if values.dtype == object:
                    values = sources[column].fillna("").astype(str).to_numpy()
                data_vars[column] = ("source", values)

        dataset = xr.Dataset(
            data_vars=data_vars,
            coords={"source": np.arange(len(sources), dtype=np.int64)},
            attrs={
                "title": "CORSO point-source emissions catalogue",
                "emission_conversion": (
                    "kilotonnes per year converted using 365.25 days per year"
                ),
                "nearby_same_name_sources_summed": str(sum_nearby_same_name).lower(),
                "nearby_source_distance_threshold_m": distance_threshold_m,
            },
        )
        dataset[id_column].attrs["long_name"] = "CORSO point-source identifier"
        dataset["longitude"].attrs["units"] = "degrees_east"
        dataset["latitude"].attrs["units"] = "degrees_north"
        for column in emission_columns:
            species = column[:-4]
            dataset[species].attrs.update(
                {
                    "units": "kg s-1",
                    "long_name": f"{species.upper()} emission rate",
                    "original_units": "kt yr-1",
                }
            )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        dataset.to_netcdf(output_path)
        return dataset

    @staticmethod
    def _sum_nearby_sources(
        sources: pd.DataFrame,
        emission_columns: list[str],
        distance_threshold_m: float,
    ) -> pd.DataFrame:
        """Combine close, same-name sources using complete-linkage clustering."""
        grouped_rows = []
        named_sources = sources.loc[sources["plant_name"].notna(), :]
        plant_names = named_sources["plant_name"].drop_duplicates()
        for plant_name in plant_names:
            same_name = named_sources.loc[
                named_sources["plant_name"] == plant_name, :
            ].reset_index(drop=True)
            if len(same_name) == 1:
                grouped_rows.append(same_name.iloc[0].to_dict())
                continue

            distances = CorsoEmissions._pairwise_haversine_distance(same_name)
            clusters = fcluster(
                linkage(squareform(distances), method="complete"),
                t=distance_threshold_m,
                criterion="distance",
            )
            for cluster_id in np.unique(clusters):
                cluster = same_name.loc[clusters == cluster_id]
                row = cluster.iloc[0].to_dict()
                longitude_radians = np.radians(
                    cluster["longitude"].astype(float).to_numpy()
                )
                row["longitude"] = np.degrees(
                    np.arctan2(
                        np.sin(longitude_radians).mean(),
                        np.cos(longitude_radians).mean(),
                    )
                )
                row["latitude"] = cluster["latitude"].astype(float).mean()
                for column in emission_columns:
                    row[column] = cluster[column].astype(float).sum()
                if len(cluster) > 1:
                    id_column = sources.columns[0]
                    row[id_column] = ",".join(cluster[id_column].astype(str))
                grouped_rows.append(row)

        unnamed_sources = sources.loc[sources["plant_name"].isna(), :]
        for _, source in unnamed_sources.iterrows():
            grouped_rows.append(source.to_dict())

        return pd.DataFrame(grouped_rows, columns=sources.columns)

    @staticmethod
    def _pairwise_haversine_distance(sources: pd.DataFrame) -> np.ndarray:
        """Return pairwise great-circle distances in metres."""
        longitude = np.radians(sources["longitude"].astype(float).to_numpy())
        latitude = np.radians(sources["latitude"].astype(float).to_numpy())
        delta_lon = longitude[:, None] - longitude[None, :]
        delta_lat = latitude[:, None] - latitude[None, :]
        haversine = (
            np.sin(delta_lat / 2) ** 2
            + np.cos(latitude[:, None])
            * np.cos(latitude[None, :])
            * np.sin(delta_lon / 2) ** 2
        )
        return 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


#: Maps the CORSO sectors to the CAMS-GLOB-ANT sector variables, for
#: :py:meth:`~emiproc.inventories.Inventory.subtract`.
CORSO_TO_CAMS_CATEGORIES = {
    "power": "ene",
    "cement": "ind",
    "iron&steel": "ind",
    "syntheticfuel": "ref",
}

#: Maps the CORSO substances to the CAMS-GLOB-ANT substance names. CO2, CO and
#: CH4 have the same name in both and need no mapping.
CORSO_TO_CAMS_SUBSTANCES = {
    "NOX": "NOx",
    "SOX": "SO2",
}

#: Catalogue columns pointing to the CORSO temporal and vertical profiles.
_PROFILE_COLUMNS = ["ID_MonthFact", "ID_WeekFact", "ID_HourFact", "ID_VertProf"]
#: Catalogue columns kept in :py:attr:`CorsoInventory.sources`.
_METADATA_COLUMNS = ["sector", "fuel", "ISO3", *_PROFILE_COLUMNS]


class CorsoInventory(PointSourceInventory):
    """The CORSO point-source emission inventory.

    The emissions are read from the CORSO catalogue CSV files and stored as
    point sources in :py:attr:`~emiproc.inventories.Inventory.gdfs`, one
    :py:class:`geopandas.GeoDataFrame` per CORSO sector, with the emissions
    converted to ``kg/y``. As a
    :py:class:`~emiproc.inventories.point_sources.PointSourceInventory`, every
    source keeps its catalogue ID, and :py:attr:`sources` holds its plant
    name, sector, fuel, country and profile IDs. Single plants can therefore
    be scaled to observations with :py:meth:`scale_plant`.

    The hourly, weekly and monthly CORSO profiles are combined into temporal
    profiles and the vertical profiles are read as well. As emiproc stores
    profiles per category and substance rather than per source, the profiles
    of the sources are combined using their (scaled) emissions as weights.
    The per source time series, scaled like the inventory, are given by
    :py:meth:`get_emission`, :py:meth:`get_emission_tser` and
    :py:meth:`get_profile`.

    To remove the CORSO sources from a gridded inventory that already contains
    them, use :py:meth:`~emiproc.inventories.Inventory.subtract` with
    :py:data:`CORSO_TO_CAMS_CATEGORIES` and :py:data:`CORSO_TO_CAMS_SUBSTANCES`.

    :arg csv_path: Directory containing the CORSO CSV files, or an already
        created :py:class:`CorsoEmissions` reader (it is copied, not changed).
    :arg substances: Names of the species to import (ex. ``["CO2", "CH4"]``).
        By default every ``*_kty`` column of the catalogue is imported.
        The names are matched case insensitively against the column prefixes
        and the inventory uses the upper case name as substance.
    :arg categories_mapping: Maps the CORSO sectors to the category names of
        the inventory. Sectors that are not given keep their CORSO name.
        Sectors mapped to ``None`` are dropped.
    :arg bbox: Optional ``(west, south, east, north)`` box in WGS84, the same
        order as for the other emiproc readers. Only the sources strictly
        inside it are kept.
    :arg min_emission: Minimal CO2 emission in kt/y required for a source, or
        for the plant it belongs to, to be imported. See
        :py:meth:`CorsoEmissions.filter_emissions`.
    :arg year: The year of the inventory, only used as metadata.
    :arg group_nearby_sources: Whether sources sharing a plant name and closer
        than ``distance_threshold_m`` are merged into a single source, whose ID
        joins the catalogue IDs with commas (ex. ``"12,13"``).
    :arg distance_threshold_m: Maximal separation of the merged sources.
    :arg read_short_name: Whether the catalogue with the short names should be
        preferred. See :py:class:`CorsoEmissions`.
    """

    #: The CORSO catalogue the inventory was read from. It is never changed,
    #: so it always holds the catalogue values.
    reader: CorsoEmissions

    def __init__(
        self,
        csv_path: str | Path | CorsoEmissions,
        substances: list[str] | None = None,
        categories_mapping: Mapping[str, str | None] | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        min_emission: Optional[float] = None,
        year: int | None = None,
        group_nearby_sources: bool = False,
        distance_threshold_m: float = 1000.0,
        read_short_name: bool = True,
    ) -> None:
        super().__init__()

        if isinstance(csv_path, CorsoEmissions):
            reader = copy_module.copy(csv_path)
            reader.df_emiss = csv_path.df_emiss.copy()
        else:
            reader = CorsoEmissions(csv_path, read_short_name=read_short_name)

        self.name = "CORSO"
        self.year = year
        self.grid = None

        if bbox is not None or min_emission is not None:
            west, south, east, north = (
                bbox if bbox is not None else (-180.0, -90.0, 180.0, 90.0)
            )
            reader.filter_emissions(west, east, south, north, min_emission=min_emission)
        self.reader = reader

        rows = reader.df_emiss.reset_index()
        id_column = rows.columns[0]
        if group_nearby_sources:
            emission_columns = [
                column for column in rows.columns if column.lower().endswith("_kty")
            ]
            rows = reader._sum_nearby_sources(
                rows, emission_columns, distance_threshold_m
            )

        missing = {"longitude", "latitude", "sector"} - set(rows.columns)
        if missing:
            raise ValueError(
                f"The CORSO catalogue is missing the columns {sorted(missing)}."
            )

        available = {
            column[:-4].upper(): column
            for column in rows.columns
            if column.lower().endswith("_kty")
        }
        if not available:
            raise ValueError("The CORSO catalogue contains no '*_kty' column.")
        if substances is None:
            selected = dict(sorted(available.items()))
        else:
            selected = {}
            for substance in substances:
                key = str(substance).upper()
                if key not in available:
                    raise ValueError(
                        f"{substance!r} is not in the CORSO catalogue."
                        f" Available: {sorted(available)}"
                    )
                selected[key] = available[key]

        sectors = rows["sector"].astype(str).str.strip()
        mapping = {sector: sector for sector in sectors}
        if categories_mapping is not None:
            mapping.update(
                {str(key).strip(): value for key, value in categories_mapping.items()}
            )
        rows = rows.assign(_category=sectors.map(mapping))
        rows = rows[rows["_category"].notna()]

        index = pd.Index(rows[id_column].to_numpy(), name=id_column)
        names = (
            rows["plant_name"].to_numpy()
            if "plant_name" in rows
            else np.full(len(rows), None)
        )
        sources = pd.DataFrame(
            {
                "name": names,
                "category": rows["_category"].astype(str).to_numpy(),
                "longitude": rows["longitude"].astype(float).to_numpy(),
                "latitude": rows["latitude"].astype(float).to_numpy(),
                **{
                    column: rows[column].to_numpy()
                    for column in _METADATA_COLUMNS
                    if column in rows
                },
            },
            index=index,
        )
        emissions = pd.DataFrame(
            {
                substance: rows[column].astype(float).to_numpy() * KTY_TO_KG_PER_YEAR
                for substance, column in selected.items()
            },
            index=index,
        )
        self._catalogue_columns = dict(selected)
        self._set_point_sources(sources, emissions, crs=WGS84)
        self._set_corso_profiles()

        self.history.append(
            f"Read {len(sources)} CORSO sources for {sorted(selected)}"
            f" in {len(self.gdfs)} categories."
        )

    def _on_factors_changed(self) -> None:
        self._set_corso_profiles()

    def _copy_point_metadata(self, inv: CorsoInventory) -> None:
        super()._copy_point_metadata(inv)
        inv.reader = self.reader
        inv._catalogue_columns = dict(self._catalogue_columns)

    def _members(self, source_id: Hashable) -> list:
        """Return the catalogue IDs of a source of the inventory."""
        catalogue_ids = self.reader.df_emiss.index
        if source_id in catalogue_ids:
            return [source_id]
        if isinstance(source_id, str) and "," in source_id:
            by_str = {str(catalogue_id): catalogue_id for catalogue_id in catalogue_ids}
            return [by_str[member] for member in source_id.split(",")]
        raise KeyError(f"Unknown source ID {source_id!r} in {self}.")

    def _source_of(self, catalogue_id: Hashable) -> Hashable:
        """Return the source of the inventory containing a catalogue ID."""
        if catalogue_id in self.sources.index:
            return catalogue_id
        for source_id in self.sources.index:
            if isinstance(source_id, str) and str(catalogue_id) in source_id.split(","):
                return source_id
        raise KeyError(f"Unknown source ID {catalogue_id!r} in {self}.")

    def for_month(self, month: int | datetime | pd.Timestamp) -> CorsoInventory:
        """Return the emissions of one month, expressed as yearly rates.

        Every source is multiplied by its CORSO monthly factor, which is 1 on
        average over the year. The result is on the same time basis as an
        inventory holding the mean of that month, ex.
        :py:class:`~emiproc.inventories.cams_global.CAMSGlobal` read with
        ``date=``, from which it can then be subtracted::

            cams = read_cams_global(files, date=date)
            cams.subtract(corso.unscaled().for_month(date), ...)

        The scaling of :py:meth:`scale_plant` is included, unless the method
        is called on :py:meth:`unscaled`.

        :arg month: The month, from 1 to 12, or a date.

        :return: A copy of the inventory holding the emissions of that month
            in ``kg/y``. It has no temporal profiles, as the month is already
            applied, and like the result of any operator it does not carry
            the point-source metadata.
        """
        self._check_point_metadata()
        if not isinstance(month, (int, np.integer)):
            month = pd.Timestamp(month).month
        if not 1 <= month <= 12:
            raise ValueError(f"{month=} must be between 1 and 12.")
        catalogue = self.reader.df_emiss
        if "ID_MonthFact" not in catalogue:
            raise ValueError("The CORSO catalogue has no monthly profiles.")

        # The catalogue sources, with the source of the inventory they belong
        # to: themselves, or their group with `group_nearby_sources`.
        owner = pd.Series(
            {
                member: source_id
                for source_id in self.sources.index
                for member in self._members(source_id)
            }
        )
        month_factor = self.reader.df_month.iloc[:, month - 1].astype(float)
        factors = catalogue.loc[owner.index, "ID_MonthFact"].map(month_factor)
        if factors.isna().any():
            raise ValueError(
                "No monthly profile for the CORSO sources"
                f" {factors.index[factors.isna()].tolist()}."
            )
        kty = catalogue.loc[owner.index, list(self._catalogue_columns.values())]
        monthly = (
            kty.astype(float)
            .mul(factors, axis=0)
            .groupby(owner.to_numpy(), sort=False)
            .sum(min_count=1)
        )
        monthly.columns = list(self._catalogue_columns)
        emissions = monthly.loc[self.sources.index] * KTY_TO_KG_PER_YEAR * self._factors

        inv = self.copy()
        inv.name = self.name
        for gdf in inv.gdfs.values():
            gdf[emissions.columns] = emissions.loc[gdf.index]
        inv.t_profiles_groups = None
        inv.t_profiles_indexes = None
        inv.history.append(f"Emissions of month {month}, as yearly rates")
        return inv

    def get_emission(
        self,
        source_id: Hashable,
        specie: str,
        requested_date: datetime | pd.Timestamp,
        interpolate_month: bool = True,
    ) -> float:
        """Emission rate of a source in kg/s at a date, scaled like the inventory.

        Same as :py:meth:`CorsoEmissions.get_emission`, multiplied by the factor
        set with :py:meth:`scale_plant`. ``source_id`` is a source of the
        inventory (a group of sources is summed) or a catalogue ID. The dates
        are in local standard time, as the CORSO temporal profiles.
        """
        self._check_point_metadata()
        factor = self.factor_of(self._source_of(source_id), specie.upper())
        return factor * sum(
            self.reader.get_emission(member, specie, requested_date, interpolate_month)
            for member in self._members(source_id)
        )

    def get_emission_tser(
        self,
        source_id: Hashable,
        specie: str,
        dates: DateValues,
        interpolate_month: bool = True,
    ) -> npt.NDArray[np.float64]:
        """Emission time series of a source in kg/s, scaled like the inventory.

        See :py:meth:`get_emission`.
        """
        self._check_point_metadata()
        dates = list(dates)
        factor = self.factor_of(self._source_of(source_id), specie.upper())
        return factor * sum(
            self.reader.get_emission_tser(member, specie, dates, interpolate_month)
            for member in self._members(source_id)
        )

    def get_profile(
        self,
        source_id: Hashable,
    ) -> tuple[npt.NDArray[np.int_], npt.NDArray[np.float64]]:
        """Vertical profile of a source, see :py:meth:`CorsoEmissions.get_profile`.

        For a group of sources, the CO2 weighted mean of their profiles.
        """
        members = self._members(source_id)
        if len(members) == 1:
            return self.reader.get_profile(members[0])
        heights, profiles = zip(*(self.reader.get_profile(m) for m in members))
        catalogue = self.reader.df_emiss
        weights = (
            catalogue.loc[members, "co2_kty"].astype(float).fillna(0.0).to_numpy()
            if "co2_kty" in catalogue
            else np.ones(len(members))
        )
        if weights.sum() <= 0:
            weights = np.ones(len(members))
        return heights[0], np.average(np.stack(profiles), axis=0, weights=weights)

    def _set_corso_profiles(self) -> None:
        """Combine the per source CORSO profiles into emiproc profiles."""
        if set(_PROFILE_COLUMNS) - set(self.sources.columns):
            self.logger.warning(
                "The CORSO catalogue has no profile columns, profiles are not set."
            )
            return
        reader = self.reader

        def combined(
            table: pd.DataFrame, profile_ids: pd.Series, weights: np.ndarray
        ) -> np.ndarray:
            """Emission weighted mean of the profiles of the sources."""
            stacked = []
            for profile_id in profile_ids:
                values = table[table.index == profile_id].to_numpy(dtype=float)
                if values.size == 0:
                    raise ValueError(f"CORSO profile {profile_id!r} is not defined.")
                stacked.append(values.flatten())
            stacked = np.stack(stacked)
            if weights.sum() <= 0:
                averaged = stacked.mean(axis=0)
            else:
                averaged = (stacked * weights[:, None]).sum(axis=0) / weights.sum()
            if not np.isfinite(averaged).all() or averaged.sum() <= 0:
                return np.full(stacked.shape[1], 1.0 / stacked.shape[1])
            return averaged / averaged.sum()

        emissions = (self._original_emissions * self._factors).fillna(0.0)
        categories: list[str] = []
        substances: list[str] = []
        temporal: list[list] = []
        vertical: list[np.ndarray] = []
        for category, group in self.sources.groupby("category", sort=True):
            for substance in emissions.columns:
                weights = emissions.loc[group.index, substance].to_numpy()
                categories.append(str(category))
                substances.append(substance)
                temporal.append(
                    [
                        MounthsProfile(
                            combined(reader.df_month, group["ID_MonthFact"], weights)
                        ),
                        WeeklyProfile(
                            combined(reader.df_week, group["ID_WeekFact"], weights)
                        ),
                        DailyProfile(
                            combined(reader.df_hour, group["ID_HourFact"], weights)
                        ),
                    ]
                )
                vertical.append(combined(reader.df_vert, group["ID_VertProf"], weights))
        if not temporal:
            return

        indexes = xr.DataArray(
            np.full((len(set(categories)), len(set(substances))), -1, dtype=int),
            dims=("category", "substance"),
            coords={
                "category": sorted(set(categories)),
                "substance": sorted(set(substances)),
            },
        )
        for position, (category, substance) in enumerate(zip(categories, substances)):
            indexes.loc[{"category": category, "substance": substance}] = position

        self.set_profiles(CompositeTemporalProfiles(temporal), indexes)
        ratios = np.stack(vertical)
        heights = (
            np.arange(1, ratios.shape[1] + 1, dtype=float) * CORSO_VERTICAL_LAYER_HEIGHT
        )
        self.set_profiles(VerticalProfiles(ratios, heights), indexes)


__all__ = [
    "CORSO_TO_CAMS_CATEGORIES",
    "CORSO_TO_CAMS_SUBSTANCES",
    "CorsoEmissions",
    "CorsoInventory",
    "interp_monthly_values",
]
