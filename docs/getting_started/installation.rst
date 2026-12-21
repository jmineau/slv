Installation
============

``slv`` needs Python 3.11 or higher. It installs ``lair`` and ``uataq`` from
pinned GitHub release tags.

The inversion cache and the sweep results file are locked with ``fcntl``, which exists
only on Linux and macOS, so they need one of those. The rest of slv does not use
``fcntl``, but slv is tested only on Linux.

Standard (uv or pip)
--------------------

.. code-block:: bash

   git clone https://github.com/jmineau/slv.git
   cd slv
   pip install -e .                  # domain, basemap, measurements, emissions
   pip install -e ".[inversion]"     # + slv.inversion (fips, PYSTILT)

With `uv <https://docs.astral.sh/uv/>`_, ``uv sync`` installs the package with the
``dev`` dependency group, which includes the ``inversion`` extra and the test, lint and
docs tools.

With ``xesmf`` (EPA / EDGAR priors)
-----------------------------------

The EPA and EDGAR priors are regridded with ``xesmf``, which needs a compiled ESMF
library from conda-forge. `pixi <https://pixi.sh>`_ installs it beside everything else,
from ``pixi.lock``:

.. code-block:: bash

   git clone https://github.com/jmineau/slv.git
   cd slv
   pixi install     # builds .pixi/envs/default
   pixi run python  # or: pixi shell

Data locations
--------------

Data outside the package are found through environment variables, read when they are
used; a missing or empty one raises ``ValueError`` naming it. The last column gives the
files slv reads under each one, with paths relative to the folder the variable names.

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Variable
     - Used for
     - Files expected
   * - ``SLV_SPATIAL_DIR``
     - census block groups (:mod:`slv.basemap`)
     - ``census/block_groups/utah/cb_2022_49_bg_500k.shp`` (with its sidecar files): the
       2022 Utah cartographic block groups from the Census Bureau
   * - ``SLV_USER_DATA_DIR``
     - ACS population, MesoWest stations, TRAX obs and point caches, PCAP events; slv also
       writes what it builds and downloads here (the TRAX caches, NOAA GML files), so the
       folder must be writable
     - ``census/raw/acs5_2022_utah_bg.csv`` (a ``GEOID`` and a ``population`` column, the
       ACS 2022 5-year table by block group); the MesoWest archive in ``mesowest/``,
       either ``synoptic/hourly/<STID>_hourly.parquet`` with ``synoptic/stations.csv`` or
       ``hourly/<STID>_hourly.parquet`` with ``stations_metadata.csv`` (what each archive
       holds: the :mod:`slv.meteorology.mesowest` docstring); optionally the archived TRAX
       transect matrices ``trax/transects/trx01_CH4_<line>_YYYY-MM.nc``. Built by slv, not
       staged: ``trax/obs.parquet``, ``trax/points_<spacing>m*.geojson``,
       ``trax/transects/network/``, ``pcap_events*.csv``, ``gml/``
   * - ``LINGROUP_DATA_DIR``
     - the TRAX line geometry
     - ``spatial/transportation/light_rail/UTA_TRAX.geojson``
   * - ``SLV_DAQ_DIR``
     - Utah DAQ Picarro files, read from ``formaldehyde_methane/data/<site>/picarro_g2307/``
       under it
     - ``formaldehyde_methane/data/<site>/picarro_g2307/<level>/YYYY_MM_<level>.dat``, one
       file a month; ``<level>`` is ``calibrated`` or ``qaqc``
   * - ``SLV_SOUNDINGS_DIR``
     - SLC soundings, for PCAP events (:mod:`slv.meteorology.pcaps`)
     - ``SLC/SLC_<YYYYmmddHH>.csv``, one file a sounding
   * - ``SLV_STILT_DIR``
     - the PYSTILT project with the footprints, read when the Jacobian is built
     - a PYSTILT project (``stilt.Project`` opens it)
   * - ``LINGROUP_MEASUREMENTS_DIR``
     - the UATAQ pipeline files that the tower and TRAX records are read from; it is
       uataq's variable and overrides uataq's default location for them
     - uataq's pipeline layout (see the uataq documentation)
   * - ``UATAQ_HOREL_DIR``
     - the Horel group's files, where uataq reads the logger that fills gaps in the TRAX
       GPS record; it is uataq's variable and overrides uataq's default location
     - uataq's layout
   * - ``LAIR_INVENTORY_DIR``
     - the emission inventories behind the EPA and EDGAR priors; it is lair's variable,
       so slv has no ``SLV_`` one for it (missing, it raises ``ValueError``)
     - lair's inventory layout (see the lair documentation)
   * - ``LAIR_GML_DIR``
     - the shared copy of NOAA GML data for ``background="gml"``; a file not there is
       downloaded into ``$SLV_USER_DATA_DIR/gml`` (on a machine with network access)
     - NOAA GML files in lair's layout
   * - ``STADIA_API_KEY``
     - Stadia map tiles (``SaltLake(tiles="terrain")``)
     - a Stadia Maps API key, not a file

What runs with no data
----------------------

With the package installed and none of the variables above set:

* the map of the valley with ``tiles=None``, the packaged measurement sites
  (``add_sites``) and the packaged CH4 point sources (``add_point_sources``);
* :func:`~slv.measurements.aggregate_obs` on a table you already have;
* :class:`~slv.inversion.config.InversionConfig` and the :class:`~slv.inversion.sweep.Sweep`
  grid, which check their settings and count their configs (running them needs the
  footprints).

The :doc:`quickstart <quickstart>` runs the map and ``aggregate_obs``, and the
:doc:`sweeps guide </guides/sweeps>` builds a ``Sweep`` grid.
