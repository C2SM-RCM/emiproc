Exporting 
=========

.. autofunction:: emiproc.exports.netcdf.nc_cf_attributes

.. autofunction:: emiproc.exports.icon.export_icon_oem

.. autofunction:: emiproc.exports.icon.make_icon_time_profiles

.. autofunction:: emiproc.exports.icon.make_icon_vertical_profiles

.. autoenum:: emiproc.exports.icon.TemporalProfilesTypes
    
.. autofunction:: emiproc.exports.rasters.export_raster_netcdf

.. autofunction:: emiproc.exports.profiles.export_inventory_profiles

.. autofunction:: emiproc.exports.utils.get_temporally_scaled_array

.. autofunction:: emiproc.exports.wrf.export_wrf_hourly_emissions

.. autofunction:: emiproc.exports.fluxie.export_fluxie

.. autofunction:: emiproc.exports.geopackage.export_to_geopackage

MicroHH
-------

.. autofunction:: emiproc.exports.microhh.export_to_microhh

:py:func:`~emiproc.exports.microhh.export_to_microhh` writes an inventory that
is already on the MicroHH grid, one ``emi_<substance>`` variable with
dimensions ``(time, category, y, x)`` in ``kg m-2 s-1``. Its temporal profiles
resolve the emissions in time; inventories without temporal profiles are
written as constant. The emission input is built in explicit steps, each of
which can be inspected::

    from datetime import datetime

    import pandas as pd

    from emiproc.exports.microhh import export_to_microhh
    from emiproc.grids import MicroHHGrid
    from emiproc.inventories.cams_global import read_cams_global
    from emiproc.inventories.corso import (
        CORSO_TO_CAMS_CATEGORIES,
        CORSO_TO_CAMS_SUBSTANCES,
        CorsoInventory,
    )
    from emiproc.plots import plot_subtraction
    from emiproc.regrid import remap_inventory

    grid = MicroHHGrid(
        xsize=300_000, ysize=300_000, itot=1500, jtot=1500,
        lon=14.46, lat=51.83, anchor="center",
    )
    bbox = grid.bbox_wgs84
    date = datetime(2021, 8, 12)

    # 1. Read the gridded inventory and the point sources. CAMS-GLOB-ANT gives
    # NOx as NO (30 g/mol) and CORSO as NO2, so CAMS is expressed as NO2.
    cams = read_cams_global(nox_files, bbox=bbox, date=date, molecular_weight=46.0)
    corso = CorsoInventory(corso_path, bbox=bbox, min_emission=1000)
    # Optional: match single plants to observations, see `scale_plant`.
    corso.scale_plant("<plant name>", observed=9.6e6)  # t CO2 / y

    # 2. Remove the catalogue point sources from the CAMS cells. `date` made
    # CAMS the mean of that month, so the point sources of that month are used.
    cams.subtract(
        corso.unscaled().for_month(date),
        category_mapping=CORSO_TO_CAMS_CATEGORIES,
        substance_mapping=CORSO_TO_CAMS_SUBSTANCES,
        search_radius=15.0,  # km, for plants CAMS holds in a neighbouring cell
    )

    # 3. Look at the field before and after, and at what was removed.
    plot_subtraction(cams, "NOx", difference=True, point_sources=corso,
                     mark_cells="clipped")

    # 4. Regrid, then 5. write.
    inv = remap_inventory(cams, grid, weights_file="cams_to_microhh_weights")
    export_to_microhh(
        inv, grid, "cams_nox_microhh.nc",
        time_range=pd.DatetimeIndex([date]),
        molecular_weight=cams.molecular_weight,
    )

The point sources for MicroHH itself are taken from ``corso.get_emission`` and
``corso.get_profile``, which include the scaling of ``scale_plant``, while
CAMS was reduced by the catalogue values.

:py:func:`~emiproc.exports.microhh.export_to_microhh` raises when the
inventory is not on the grid, so the regridding step cannot be forgotten.
Pass ``molecular_weight`` explicitly, as the remapped inventory no longer
carries the attributes of the reader. Outputs are written through
:py:func:`~emiproc.exports.utils.write_netcdf`, which replaces the file
atomically, so rewriting an output that is still open in a notebook works.


Gral
----
.. automodule:: emiproc.exports.gral
    :members:


Export helpers
--------------

.. autofunction:: emiproc.exports.utils.get_temporally_scaled_array

.. autofunction:: emiproc.exports.utils.write_netcdf
