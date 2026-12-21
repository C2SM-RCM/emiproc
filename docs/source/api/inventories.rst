Inventories
===========


Inventory Class
---------------

.. autoclass:: emiproc.inventories.Inventory
    :members:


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

.. autofunction:: emiproc.inventories.cams_global.read_cams_global

.. autoclass:: emiproc.inventories.wetcharts.WetCHARTs
    :special-members: __init__