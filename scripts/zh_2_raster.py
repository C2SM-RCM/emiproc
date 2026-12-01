"""Script used for creating raster data of zurich for the ICOS-cities project.

The idea of this scripts is to produce raster files for zurich.

Several outputs can be produced on the same grid (see ``OUTPUTS``):

* ``combined``: the zurich inventory inside the city, and the swiss inventory
  outside of it (rescaled such that the swiss total is conserved).
* ``city``: only the zurich inventory, cropped to the city boundaries.
* ``swiss_in_zh``: only the swiss inventory, cropped to the city boundaries.

The swiss inventory is only loaded if one of the outputs requires it.
"""

# %%
# autoreload modules in interactive python
#%load_ext autoreload
#%autoreload 2
# %%
from datetime import datetime
from enum import Enum
from math import floor
from pathlib import Path
import logging

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from shapely.ops import transform
from shapely.geometry import Point, Polygon, LineString
from pyproj import Transformer
import matplotlib.pyplot as plt

from emiproc.inventories import Inventory
from emiproc.plots import plot_inventory
from emiproc.exports.netcdf import nc_cf_attributes
from emiproc.grids import LV95, WGS84, RegularGrid
from emiproc.inventories.swiss import SwissRasters
from emiproc.inventories.utils import (
    add_inventories,
    crop_with_shape,
    drop,
    get_total_emissions,
    scale_inventory,
    group_categories,
)
from emiproc.human_respiration import (
    load_data_from_quartieranalyse,
    people_to_emissions,
    EmissionFactor,
)
from emiproc.inventories.zurich import MapLuftZurich

from emiproc.regrid import remap_inventory
from emiproc.speciation import merge_substances, speciate, speciate_inventory
from emiproc.utilities import SEC_PER_YR
from emiproc.exports.netcdf import nc_cf_attributes
from emiproc.exports.rasters import export_raster_netcdf
from emiproc.utilities import Units
from emiproc.exports.geopackage import export_to_geopackage
from emiproc.inventories.zurich.duck import DuckDBInventory

# %% define some parameters for the output

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

YEAR = 2024


class Output(Enum):
    """The different outputs the script can produce."""

    # zurich inventory inside the city + swiss inventory outside
    COMBINED = "combined"
    # zurich inventory cropped to the city
    CITY = "city"
    # swiss inventory cropped to the city
    SWISS_IN_ZH = "swiss_in_zh"


# Which outputs to produce, any subset of Output
OUTPUTS = [Output.COMBINED]
# OUTPUTS = [Output.CITY, Output.SWISS_IN_ZH]

# Substances to keep in the outputs. None keeps all of them.
# Names are the ones after the substance renaming (ex: "CO", "CO2", "NOx").
# If SPLIT_BIOGENIC_CO2 is True, use "CO2_fos"/"CO2_bio" instead of "CO2".
SUBSTANCES: list[str] | None = None
# SUBSTANCES = ["CO"]

# Paths to data
data_dir = Path("/newhome/coli/emiproc/files/ch")
swiss_data_path = data_dir / "CH_emissions_EMIS-Daten_1990-2050_Submission_2024_CO2_biog_NOx_CO2_CH4_CO.csv"
outdir = data_dir / "exports"
mapluft_dir = Path("/newhome/coli/Data/mapluft_kanton")
duckdbs_dir = Path("/input/CH_EMISSIONS/MapLuft/Emissions/duckdbs")


# Choose here which data file to use
# Duck db is the new version, it contains all years in one file
#inv_file = mapluft_dir / f"mapLuft_{YEAR}_v2024.gdb"
inv_file = duckdbs_dir / f"emikat_v2026a.db"

# CRS of the output, can be WGS84 or LV95
OUTPUT_CRS = LV95
# edge of the raster cells (in meters)
RASTER_EDGE = 100

# OUTPUT_GRID = "Regular"
OUTPUT_GRID = "footprints"
footprint_file = data_dir / "footprints/zurich_footprint_220713.nc"


VERSION = "v4.0"

# Whether to split the biogenic CO2 and the antropogenic CO2
SPLIT_BIOGENIC_CO2 = False

# Whether to add the human respiration
ADD_HUMAN_RESPIRATION = True
# File with the data required for the human respiration
quartier_anlyse_dir = Path("/input/GIS/Zuerich/Quartieranalyse/v202605")
quartier_anlyse_file = quartier_anlyse_dir / "Quartieranalyse_-OGD.gpkg"


output_unit = Units.KG_PER_YEAR

# Whether to group categories to the GNRF categories
USE_GNRF = True


# Whether to split the F category of the GNRF into 4 subcategories for accounting
# for the different vehicle types (cars, light duty, heavy duty, two wheels)
SPLIT_GNRF_ROAD_TRANSPORT = False


# %% Check some parameters and create the output directory
if not OUTPUTS or not all(isinstance(o, Output) for o in OUTPUTS):
    raise ValueError(f"{OUTPUTS=} must be a non empty list of {Output}")

# Deduce from the outputs what needs to be processed
# The swiss inventory outside of zurich is needed only for the combined output
NEED_SWISS_OUTSIDE = Output.COMBINED in OUTPUTS
# The swiss inventory needs to be loaded at all
NEED_SWISS = NEED_SWISS_OUTSIDE or Output.SWISS_IN_ZH in OUTPUTS
# The zurich inventory is used in combined and city
NEED_ZURICH = NEED_SWISS_OUTSIDE or Output.CITY in OUTPUTS

# When filtering substances, some categories might disappear
IGNORE_MISSING_CATEGORIES = SUBSTANCES is not None

weights_dir = outdir / f"weights_files_{OUTPUT_GRID}_{RASTER_EDGE}_{YEAR}_{VERSION}_crs{OUTPUT_CRS}"
weights_dir.mkdir(exist_ok=True, parents=True)

if SPLIT_GNRF_ROAD_TRANSPORT and not USE_GNRF:
    raise ValueError("Cannot split GNRF if not using GNRF")

if NEED_SWISS:
    # Swiss inventory code works only if the raster is the same as the swiss raster (100 m )
    assert RASTER_EDGE == 100
    # Need to have the same categories between swiss and zurich
    assert USE_GNRF

if SPLIT_GNRF_ROAD_TRANSPORT and Output.SWISS_IN_ZH in OUTPUTS and not NEED_ZURICH:
    raise ValueError(
        "Splitting the road transport of the swiss inventory requires the zurich"
        " inventory. Add 'city' or 'combined' to the OUTPUTS."
    )


def filter_substances(inv: Inventory, name: str) -> Inventory:
    """Keep only the substances from SUBSTANCES (if activated)."""
    if SUBSTANCES is None:
        return inv
    missing = [sub for sub in SUBSTANCES if sub not in inv.substances]
    if missing:
        raise ValueError(
            f"Substances {missing} not in the {name} inventory: {inv.substances}"
        )
    return drop(inv, substances=list(SUBSTANCES), keep_instead_of_drop=True)


# %%
def load_zurich_shape(
    zh_raw_file="/newhome/coli/Documents/zurich_footprints/data/Zurich_borders.txt",
    crs_file: int = WGS84,
    crs_out: int = LV95,
) -> Polygon:
    with open(zh_raw_file, "r") as f:
        points_list = eval(f.read())
        zh_poly = Polygon(points_list[0])
        zh_poly_df = gpd.GeoDataFrame(geometry=[zh_poly], crs=crs_file).to_crs(crs_out)
        zh_poly = zh_poly_df.geometry.iloc[0]
        return zh_poly


# Shape of the city in LV95, used for all the cropping
zh_shape_lv95 = load_zurich_shape()

# %% load the zurich inventory
if NEED_ZURICH:
    if inv_file.suffix == ".gdb":
        inv = MapLuftZurich(inv_file)
    else:

        inv = DuckDBInventory(inv_file, year=YEAR)
        # Convert substances to upper case
        rename_dict = {sub.upper(): [sub] for sub in inv.substances if sub != "nox"}
        rename_dict["NOx"] = ["nox"]
        inv = merge_substances(inv, rename_dict)

    #%%
    export_to_geopackage(
        inv,
        filepath=inv_file.with_suffix('.gpkg')
    )


# %% create the zurich swiss grid

if OUTPUT_GRID == "Regular":
    zh_shape = zh_shape_lv95
    x_min, y_min, x_max, y_max = zh_shape.bounds

    if OUTPUT_CRS == LV95:
        dx, dy = RASTER_EDGE, RASTER_EDGE

    elif OUTPUT_CRS == WGS84:
        transformer = Transformer.from_crs(LV95, WGS84, always_xy=True)
        x_mid = (x_min + x_max) / 2
        y_mid = (y_min + y_max) / 2
        line = LineString([(x_mid, y_mid), (x_mid + RASTER_EDGE, y_mid + RASTER_EDGE)])
        coords = transform(transformer.transform, line).xy
        # First calcualate the edges in WGS84
        dx = abs(coords[0][1] - coords[0][0])
        dy = abs(coords[1][0] - coords[1][1])

        dx = round(dx, 5)
        dy = round(dy, 5)

        # But the zurich border also
        zh_shape = transform(transformer.transform, zh_shape)
        x_min, y_min, x_max, y_max = zh_shape.bounds

    else:
        raise ValueError("Output CRS not supported")



    # Round the min to be a multiple of the dx
    x_min = dx * floor(x_min / dx)
    y_min = dy * floor(y_min / dy)
    grid = RegularGrid(
        xmin=x_min,
        ymin=y_min,
        xmax=x_max,
        ymax=y_max,
        dx=dx,
        dy=dy,
        crs=OUTPUT_CRS,
        name="Zurich",
    )
elif OUTPUT_GRID == "footprints":

    ds = xr.open_dataset(footprint_file)

    measurement_coordinates = 2680911.322, 1248390.798

    # Rename the indexes
    ds["x_lv95"] = ds.x + measurement_coordinates[0]
    ds["y_lv95"] = ds.y + measurement_coordinates[1]
    # Assing x and y as dimensions
    ds = ds.set_coords(["x_lv95", "y_lv95"])

    # Create a new dataset with the new coordinates

    # Fromat the integer timestep to a datetime object
    # Format is yymmddhhMM
    datetime = pd.to_datetime(ds["timestep"].values, format="%y%m%d%H%M")
    ds = ds.assign_coords(datetime=("timestep", datetime))
    # Add georeference to the dataset
    # ds = ds.rio.write_crs("LV95").rio.set_spatial_dims(x_dim="x", y_dim="y")


    # Get only the cells of the grid where footprint is greater than 0
    x_coords = ds.x_lv95.values
    y_coords = ds.y_lv95.values
    d2 = 5.0  # meters, half the size of the cells
    d_out = 10.0  # meters, size of the cells of the output grid
    grid = RegularGrid(
        xmin=x_coords.min() - d2,
        ymin=y_coords.min() - d2,
        dx=d_out,
        dy=d_out,
        nx=len(x_coords),
        ny=len(y_coords),
        crs="LV95",
        name="Zurich_footprints",
    )

grid
# %% Split the biogenic CO2 and filter the substances
if NEED_ZURICH:
    if SPLIT_BIOGENIC_CO2:
        from emiproc.inventories.zurich.speciation_co2_bio import ZH_CO2_BIO_RATIOS

        inv = speciate(inv, "CO2", ZH_CO2_BIO_RATIOS, drop=True)

    inv = filter_substances(inv, "zurich")

# %% do the actual remapping of zurich to rasters
if NEED_ZURICH:
    zh_cropped = crop_with_shape(inv, zh_shape_lv95)
    zh_cropped.to_crs(OUTPUT_CRS)
    zh_inv = remap_inventory(
        zh_cropped,
        grid,
    )


# %% change the categories
if NEED_ZURICH and USE_GNRF:

    from emiproc.inventories.zurich.gnrf_groups import ZH_2_GNFR, ZH_DUCK_2_GNFR

    if isinstance(inv, DuckDBInventory):
        ZH_2_GNFR = ZH_DUCK_2_GNFR

    if SPLIT_GNRF_ROAD_TRANSPORT:
        if isinstance(inv, DuckDBInventory):
            raise NotImplementedError(
                "Splitting GNRF road transport not implemented for DuckDB inventory"
            )
        ZH_2_GNFR = ZH_2_GNFR.copy()
        # Remove the road transport from the GNRF
        ZH_2_GNFR.pop("GNFR_F")
        splitted_cats = {
            "GNFR_F-cars": [
                "c1301_Personenwagen_Emissionen_Kanton",
                "c1306_StartStopTankatmung_Emissionen_Kanton",
            ],
            "GNFR_F-light_duty": [
                "c1307_Lieferwagen_Emissionen_Kanton",
            ],
            "GNFR_F-heavy_duty": [
                "c1302_Lastwagen_Emissionen_Kanton",
                "c1304_Linienbusse_Emissionen_Kanton",
                "c1305_Trolleybusse_Emissionen_Kanton",
                "c1308_Reisebusse_Emissionen_Kanton",
            ],
            "GNFR_F-two_wheels": [
                "c1303_Motorraeder_Emissionen_Kanton",
            ],
        }
        # add this to the mapping
        ZH_2_GNFR |= splitted_cats

    zh_inv = group_categories(
        zh_inv, ZH_2_GNFR, ignore_missing=IGNORE_MISSING_CATEGORIES
    )

# %% load the swiss inventory when needed
if NEED_SWISS:
    data_path = Path("/newhome/coli/emiproc/files/ch")
    inv_ch = SwissRasters(
        filepath_csv_totals=data_path / "CH_emissions_EMIS-Daten_1990-2050_Submission_2024_CO2_biog_NOx_CO2_CH4_CO.csv",
        filepath_point_sources=data_path / "swissprtr-daten-2007-2024.xlsx",
        rasters_dir=data_path / "ekat_gridascii",
        rasters_str_dir=data_path / "ekat_str_gridascii",
        requires_grid=True,
        # requires_grid=False,
        year=YEAR,
    )
    inv_ch = drop(inv_ch, categories=["na"])
    merge_substances(inv_ch, {"CO2_bio": ["CO2_biog"]}, inplace=True)
    merge_substances(inv_ch, {"CO2_fos": ["CO2"]}, inplace=True)

    if not SPLIT_BIOGENIC_CO2:
        merge_substances(inv_ch, {"CO2": ["CO2_fos", "CO2_bio"]}, inplace=True)

    inv_ch.history.append(
        "the map of CO2 for evstr was used for BC and CO2-bio as they did not exist"
    )

    inv_ch = filter_substances(inv_ch, "swiss")

    from emiproc.inventories.categories_groups import CH_2_GNFR

    categories_available = set(inv_ch.categories)
    # Remove the missing categories
    our_CH_2_GNFR = {
        new_cat: [c for c in cats if c in categories_available]
        for new_cat, cats in CH_2_GNFR.items()
    }
    groupped_ch = group_categories(inv_ch, our_CH_2_GNFR)

    if SPLIT_GNRF_ROAD_TRANSPORT:
        # Calculate splitting ratios in zurich
        total_emisson = get_total_emissions(zh_inv)
        speciation_dict = {}
        for sub, cat_dic in total_emisson.items():
            # Get the categories of the GNRF-F
            f_cat_dict = {
                cat: val for cat, val in cat_dic.items() if cat.startswith("GNFR_F")
            }
            # Get the total of the GNRF-F
            f_total = sum(f_cat_dict.values())
            # Calculate the ratios
            catsub = ("GNFR_F", sub)
            if catsub in groupped_ch._gdf_columns:
                speciation_dict[catsub] = {
                    (cat, sub): val / f_total for cat, val in f_cat_dict.items()
                }

        groupped_ch = speciate_inventory(groupped_ch, speciation_dict, drop=True)

    if NEED_SWISS_OUTSIDE:
        ch_outside_zh = crop_with_shape(
            groupped_ch,
            zh_shape_lv95,
            keep_outside=True,
            modify_grid=False,
            #weight_file=weights_dir / "ch_out_zh",
        )
    ch_inside_zh = crop_with_shape(
        groupped_ch,
        zh_shape_lv95,
        keep_outside=False,
        modify_grid=False,
        #weight_file=weights_dir / "ch_in_zh",
    )


# %% Remap the swiss inventory
if NEED_SWISS_OUTSIDE:
    ch_outside_zh.to_crs(OUTPUT_CRS)
    remapped_ch_out = remap_inventory(
        ch_outside_zh,
        grid,
        # weights_file=(weights_dir / f"swiss_around_zh_2_{RASTER_EDGE}x{RASTER_EDGE}"),
    )
if Output.SWISS_IN_ZH in OUTPUTS:
    ch_inside_zh_remap = ch_inside_zh.copy()
    ch_inside_zh_remap.to_crs(OUTPUT_CRS)
    swiss_in_zh_inv = remap_inventory(ch_inside_zh_remap, grid)

# %% Rescale the swiss and add it, the scaling is made such that the
# mapluft inventory is not changed and the total swiss inventory is also not changed
# so we only scale the region outside of zurich to compensate
if NEED_SWISS_OUTSIDE:
    # get the total inside zurich from mapluft
    mapluft_total = get_total_emissions(zh_inv)
    # get the total inside zurich from swiss inv
    swiss_out_total = get_total_emissions(ch_outside_zh)
    swiss_total = get_total_emissions(groupped_ch)
    # calculates scalings
    scaling_factors = {}
    for sub, cat_dic in swiss_total.items():
        if sub not in mapluft_total.keys():
            continue
        scaling_factors[sub] = {}
        for cat, total in cat_dic.items():
            if cat == "__total__" or cat not in mapluft_total[sub]:
                continue
            # we want scaling_factor * swiss_out + mapluft = swiss_total
            scaling_factor = (total - mapluft_total[sub][cat]) / swiss_out_total[sub][
                cat
            ]
            scaling_factors[sub][cat] = scaling_factor
    # rescale inventory
    rescaled_ch = scale_inventory(remapped_ch_out, scaling_factors)
    # add the inventories
    combined_inv = add_inventories(zh_inv, rescaled_ch)

# %% Collect the outputs
output_invs: dict[Output, Inventory] = {}
if Output.COMBINED in OUTPUTS:
    output_invs[Output.COMBINED] = combined_inv
if Output.CITY in OUTPUTS:
    output_invs[Output.CITY] = zh_inv
if Output.SWISS_IN_ZH in OUTPUTS:
    output_invs[Output.SWISS_IN_ZH] = swiss_in_zh_inv

# %% Add the human respiration
if ADD_HUMAN_RESPIRATION:
    co2_hr_name = "CO2_bio" if SPLIT_BIOGENIC_CO2 else "CO2"
    emission_factor = {
        ("people_living", co2_hr_name): EmissionFactor.ROUGH_ESTIMATON,
        ("people_working", co2_hr_name): EmissionFactor.ROUGH_ESTIMATON,
        ("people_living", "N2O"): EmissionFactor.N2O_MITSUI_ET_ALL,
        ("people_working", "N2O"): EmissionFactor.N2O_MITSUI_ET_ALL,
        ("people_living", "CH4"): EmissionFactor.CH4_POLAG_KEPPLER,
        ("people_working", "CH4"): EmissionFactor.CH4_POLAG_KEPPLER,
    }
    if SUBSTANCES is not None:
        emission_factor = {
            (cat, sub): ef
            for (cat, sub), ef in emission_factor.items()
            if sub in SUBSTANCES
        }
    if not emission_factor:
        logging.info(
            f"No human respiration substance in {SUBSTANCES=}, skipping respiration."
        )

if ADD_HUMAN_RESPIRATION and emission_factor:

    # Load the data. It is available for the whole Kanton of zurich,
    # which covers the whole grid of the output
    df_quariter = load_data_from_quartieranalyse(quartier_anlyse_file)
    # Load into an emiproc Inventory
    raw_resp_inv = people_to_emissions(
        df_quariter,
        # Assumes people spend 60% of their time at home and 40% at work
        time_ratios={"people_living": 0.6, "people_working": 0.4},
        emission_factor=emission_factor,
    )

    # Group the categories
    resp_inv = raw_resp_inv.copy()
    if USE_GNRF:
        resp_inv = group_categories(
            resp_inv,
            {
                "GNFR_O": ["people_living", "people_working"],
            },
        )

    substances_tag = "all" if SUBSTANCES is None else "-".join(SUBSTANCES)

    def remap_resp(inside_zh_only: bool) -> Inventory:
        """Remap the respiration, cropped to the city or on the full grid."""
        this_resp = resp_inv
        if inside_zh_only:
            this_resp = crop_with_shape(this_resp, zh_shape_lv95)
        this_resp = this_resp.copy()
        this_resp.to_crs(OUTPUT_CRS)
        return remap_inventory(
            this_resp,
            grid,
            weights_file=weights_dir
            / f"resp_weights_{'inside' if inside_zh_only else 'full'}_{substances_tag}_{quartier_anlyse_dir.stem}_{quartier_anlyse_file.stem}",
        )

    # The combined output covers the whole grid, the others only the city
    if Output.COMBINED in OUTPUTS:
        output_invs[Output.COMBINED] = add_inventories(
            output_invs[Output.COMBINED], remap_resp(inside_zh_only=False)
        )
    if Output.CITY in OUTPUTS or Output.SWISS_IN_ZH in OUTPUTS:
        remapped_resp_inside = remap_resp(inside_zh_only=True)
        for name in [Output.CITY, Output.SWISS_IN_ZH]:
            if name in OUTPUTS:
                output_invs[name] = add_inventories(
                    output_invs[name], remapped_resp_inside
                )

# %% Populate the dataframe of the output

# Name used in the file and descriptions of each output
output_specs = {
    Output.COMBINED: dict(
        file_tag="inside_swiss",
        title=f"Zurich {YEAR} emission inventory",
        source="https://www.stadt-zuerich.ch/gud/de/index/umwelt_energie/luftqualitaet/schadstoffquellen/emissionskataster.html",
        history=(
            "Created from original GIS inventory mapLuft of the city of Zurich by"
            " rasterizing all point, line and area sources. Outside of the city,"
            " the swiss inventory was used and rescaled to conserve the swiss total."
        ),
    ),
    Output.CITY: dict(
        file_tag="cropped",
        title=f"Zurich {YEAR} emission inventory",
        source="https://www.stadt-zuerich.ch/gud/de/index/umwelt_energie/luftqualitaet/schadstoffquellen/emissionskataster.html",
        history=(
            "Created from original GIS inventory mapLuft of the city of Zurich by"
            " rasterizing all point, line and area sources"
        ),
    ),
    Output.SWISS_IN_ZH: dict(
        file_tag="swiss_cropped",
        title=f"Swiss {YEAR} emission inventory inside the city of Zurich",
        source="Swiss national emission inventory",
        history=(
            "Created from the swiss national inventory rasters, cropped to the"
            " boundaries of the city of Zurich and remapped to the output grid."
        ),
    ),
}

out_paths: dict[Output, Path] = {}
for output_name, out_inv in output_invs.items():
    spec = output_specs[output_name]
    out_inv.year = YEAR
    out_path = export_raster_netcdf(
        out_inv,
        outdir
        /  "_".join(
            [
                "zurich",
                spec["file_tag"],
                "Fsplit" if SPLIT_GNRF_ROAD_TRANSPORT else "",
                *([] if SUBSTANCES is None else ["-".join(SUBSTANCES)]),
                f"{RASTER_EDGE}x{RASTER_EDGE}" if OUTPUT_GRID == "Regular" else "footprints",
                inv_file.stem if output_name != Output.SWISS_IN_ZH else "swiss",
                VERSION,
                f"crs{OUTPUT_CRS}",
                "rasters.nc",
            ]
        ) ,
        unit=output_unit,
        group_categories=True,
        netcdf_attributes=nc_cf_attributes(
            author="Lionel Constantin, Empa",
            contact="lionel.constantin@empa.ch",
            title=spec["title"],
            source=spec["source"],
            comment="Created for use in the EU project ICOS-Cities",
            history=spec["history"],
            additional_attributes={
                "swiss_coordinate_system_lv95": "https://www.swisstopo.admin.ch/en/knowledge-facts/surveying-geodesy/coordinates/swiss-coordinates.html",
                "comment_lv95": (
                    "In original LV95 system, x denote northings and y eastings. They have"
                    " been exchanged here for better compatibility with lon/lat."
                ),
                "copyright_notice": "",
                "script_version": VERSION,
                "emiproc_history": str(out_inv.history),
            },
            script=Path(__file__) if "__file__" in globals() else None,
        ),
        categories_description={
            "GNFR_A": "Public Power",
            "GNFR_B": "Industry",
            "GNFR_C": "Other Stationary Combustion",
            "GNFR_D": "Fugitives",
            "GNFR_E": "Solvents",
            "GNFR_F": "Road Transport",
            "GNFR_F-cars": "Road Transport - Cars",
            "GNFR_F-light_duty": "Road Transport - Light Duty Vehicules",
            "GNFR_F-heavy_duty": "Road Transport - Heavy Duty Vehicules",
            "GNFR_F-two_wheels": "Road Transport - Two Wheels Vehicles",
            "GNFR_G": "Shipping",
            "GNFR_H": "Aviation",
            "GNFR_I": "OffRoad",
            "GNFR_J": "Waste",
            "GNFR_K": "Agriculture Livestock",
            "GNFR_L": "Agriculture Other",
            "GNFR_O": "Human Respiration",
            "GNFR_R": "Others",
        }
    )
    out_paths[output_name] = out_path
    print(f"Output '{output_name.value}' written to {out_path}")

# %% Compare the totals inside the city when both are available
if Output.CITY in output_invs and Output.SWISS_IN_ZH in output_invs:
    city_totals = get_total_emissions(output_invs[Output.CITY])
    swiss_totals = get_total_emissions(output_invs[Output.SWISS_IN_ZH])
    for sub in sorted(set(city_totals) | set(swiss_totals)):
        print(f"Total {sub} inside Zurich [kg/y]:")
        print(
            pd.DataFrame(
                {
                    "city": city_totals.get(sub, {}),
                    "swiss_in_zh": swiss_totals.get(sub, {}),
                }
            )
        )

# %%
plt.style.use("default")

for output_name, out_inv in output_invs.items():
    plots_dir = out_paths[output_name].with_suffix(".plots")
    to_plot = [(out_inv, output_name.value)]
    if output_name == Output.COMBINED:
        to_plot += [
            (rescaled_ch, "ch_outside_rescaled"),
            (ch_inside_zh, "ch_inside_zh"),
        ]
    for inv_to_plot, name in to_plot:
        out_dir = plots_dir / name
        out_dir.mkdir(exist_ok=True, parents=True)
        plot_inventory(inv_to_plot, out_dir=out_dir, total_only=True)
        print(out_dir)
# %%
