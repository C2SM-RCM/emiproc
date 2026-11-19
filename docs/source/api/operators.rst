Operators
=========


Inventory Operators
-------------------

.. autofunction:: emiproc.inventories.utils.add_inventories

.. autofunction:: emiproc.inventories.utils.combine_inventories

.. autofunction:: emiproc.inventories.utils.scale_inventory

.. autofunction:: emiproc.inventories.utils.get_total_emissions

.. autofunction:: emiproc.inventories.utils.drop

.. autofunction:: emiproc.inventories.utils.gdf_to_gdfs



Avoiding double counting
------------------------

Two inventories often describe the same emissions, for example a global
gridded inventory and a database of the large point sources it contains.
Adding them with :py:func:`~emiproc.inventories.utils.add_inventories` would
count those sources twice.

:py:meth:`~emiproc.inventories.Inventory.subtract` removes the emissions of
one inventory from another, in place. The inventory to remove is remapped onto
the grid of the target first, so point, shaped and gridded sources are all
supported. The emissions before the first subtraction are kept in
``gdf_original``::

    gridded_inv.subtract(point_sources_inv, category_mapping={"power": "ene"})
    gridded_inv.gdf_original  # before
    gridded_inv.gdf           # after, used by remapping and exporting

It reads the emission values, so apply it **before**
:py:func:`~emiproc.inventories.utils.group_categories` or
:py:func:`~emiproc.regrid.remap_inventory`, while the categories of the two
inventories can still be matched.

The subtraction works on the annual emissions of
:py:attr:`~emiproc.inventories.Inventory.gdf`, so the annual budget is exact,
but the emissions removed from each time step follow the temporal profile of
the target inventory. When the detailed sources exceed what the target holds in
a cell, ``negative_policy`` decides whether the residual is clipped to zero
(the default, with a warning), rejected, or kept negative.
``subtraction_summary`` compares what was requested with what was actually
removed and lists the clipped cells.

Two inventories rarely agree on the cell and on the size of every source, so
that a cell-by-cell subtraction leaves a part of the detailed sources in the
target. Two options, both for ``negative_policy="clip"``, deal with it::

    gridded_inv.subtract(
        point_sources_inv,
        category_mapping={"power": "ene"},
        search_radius=15.0,     # km
        spread_remainder=True,
    )

* ``search_radius`` takes what the cell of a source does not hold from the same
  category in the nearest cells within that distance. It is meant for sources
  that the target holds in a neighbouring cell and leaves everything else
  untouched.
* ``spread_remainder`` removes what is still missing from the same category
  over the whole grid, in proportion to the remaining emissions. The total of
  the category then decreases by exactly the detailed sources, as long as it
  holds enough. It is meant for inventories that agree on the total of a
  category but not on its distribution, and it lowers all the remaining
  emissions of the category, also far away from the sources.

``subtraction_summary`` reports how much each of them removed in
``removed_from_neighbours_kg_y`` and ``removed_by_spreading_kg_y``.

:py:func:`~emiproc.plots.plot_subtraction` and
:py:func:`~emiproc.plots.plot_emission_field` show the field before and after
the subtraction and the emissions removed, optionally with the point sources
and the affected cells outlined::

    from emiproc.plots import plot_subtraction

    plot_subtraction(gridded_inv, "CO2", difference=True,
                     point_sources=point_sources_inv, mark_cells="clipped")

.. autofunction:: emiproc.plots.plot_subtraction

.. autofunction:: emiproc.plots.plot_emission_field

Profiles Operators 
------------------

A set of operators to manipulate profiles in inventories.


.. autofunction:: emiproc.inventories.utils.country_to_cells

.. autofunction:: emiproc.inventories.utils.interpolate_temporal_profiles

Geometric Transformations 
-------------------------

.. autofunction:: emiproc.inventories.utils.crop_with_shape

.. autofunction:: emiproc.inventories.utils.clip_box

.. autofunction:: emiproc.regrid.remap_inventory