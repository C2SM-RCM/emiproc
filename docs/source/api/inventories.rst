Inventories
===========


Inventory Class
---------------

.. autoclass:: emiproc.inventories.Inventory
    :members:

.. autoclass:: emiproc.inventories.point_sources.PointSourceInventory
    :members: select, scale_plant, factor_of, unscaled


Available Inventories 
---------------------

.. autoclass:: emiproc.inventories.tno.TNO_Inventory
    :special-members: __init__

.. autofunction:: emiproc.inventories.tno.read_tno_gridded_profiles

.. autoclass:: emiproc.inventories.edgar.EDGARv8
    :special-members: __init__

.. autofunction:: emiproc.inventories.edgar.download_edgar_files

.. autoclass:: emiproc.inventories.swiss.SwissRasters
    :special-members: __init__

.. autofunction:: emiproc.inventories.swiss.read_prtr

.. autoclass:: emiproc.inventories.zurich.MapLuftZurich
    :special-members: __init__

.. autoclass:: emiproc.inventories.zurich.duck.DuckDBInventory
    :special-members: __init__

.. autoclass:: emiproc.inventories.netcdf_raster.NetcdfRaster
    :special-members: __init__

.. autoclass:: emiproc.inventories.gfas.GFAS_Inventory
    :special-members: __init__

.. autoclass:: emiproc.inventories.gfed.GFED4_Inventory
    :special-members: __init__

.. autoclass:: emiproc.inventories.gfed.GFEDv51
    :special-members: __init__

.. autofunction:: emiproc.inventories.gfed.download_gfedv51

.. autoclass:: emiproc.inventories.lpjguess.LPJ_GUESS_Inventory
    :special-members: __init__

.. autoclass:: emiproc.inventories.saunois.Saunois
    :special-members: __init__

.. autoclass:: emiproc.inventories.gral.GralInventory
    :special-members: __init__

.. autoclass:: emiproc.inventories.cams_reg_aq.CAMS_REG_AQ
    :special-members: __init__

.. autoclass:: emiproc.inventories.cams_global.CAMSGlobal
    :special-members: __init__

.. autoclass:: emiproc.inventories.corso.CorsoInventory
    :special-members: __init__
    :members: for_month, get_emission, get_emission_tser, get_profile

.. autoclass:: emiproc.inventories.corso.CorsoEmissions
    :members:

:py:class:`~emiproc.inventories.corso.CorsoInventory` reads the CORSO
catalogue as a
:py:class:`~emiproc.inventories.point_sources.PointSourceInventory`: the
sources are stored as points in :py:attr:`~emiproc.inventories.Inventory.gdfs`
in ``kg/y``, one category per CORSO sector, indexed by their catalogue ID, and
``sources`` describes each of them (plant name, sector, fuel, coordinates).
Single plants can be scaled to observations::

    from emiproc.inventories.corso import CorsoInventory

    corso = CorsoInventory(corso_path, bbox=(west, south, east, north))
    corso.scale_plant("<plant name>", observed=9.6e6, energy_mwh=9.8e6)
    corso.scaling  # what was scaled, with the CO2 intensity in t/MWh

The scaling is always applied to the catalogue values, so calling it again
replaces it. ``corso.unscaled()`` returns the catalogue values,
``corso.for_month(date)`` the emissions of one month as yearly rates, and
``corso.get_emission`` / ``corso.get_profile`` give the per source time series
including the scaling. :py:class:`~emiproc.inventories.corso.CorsoEmissions`
remains available as the lower level reader of the CSV files.

A global inventory such as
:py:class:`~emiproc.inventories.cams_global.CAMSGlobal` already contains the
emissions of those point sources. Remove them with
:py:meth:`~emiproc.inventories.Inventory.subtract` before adding the point
sources explicitly::

    from emiproc.inventories.cams_global import read_cams_global
    from emiproc.inventories.corso import (
        CORSO_TO_CAMS_CATEGORIES,
        CORSO_TO_CAMS_SUBSTANCES,
    )

    cams = read_cams_global(nox_files, bbox=(west, south, east, north), date=date)
    cams.subtract(
        corso.unscaled().for_month(date),
        category_mapping=CORSO_TO_CAMS_CATEGORIES,
        substance_mapping=CORSO_TO_CAMS_SUBSTANCES,
    )

CORSO sectors map to ``power`` -> ``ene``, ``cement`` and ``iron&steel`` ->
``ind`` and ``syntheticfuel`` -> ``ref``, and the substances ``NOX`` ->
``NOx`` and ``SOX`` -> ``SO2``. Several CAMS files given to
:py:func:`~emiproc.inventories.cams_global.read_cams_global` are summed per
sector, so this mapping also works for CO2, which is split over two files.

.. autofunction:: emiproc.inventories.cams_global.read_cams_global

.. autoclass:: emiproc.inventories.wetcharts.WetCHARTs
    :special-members: __init__
