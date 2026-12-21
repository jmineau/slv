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
used; a missing or empty one raises ``ValueError`` naming it.

.. list-table::
   :header-rows: 1

   * - Variable
     - Used for
   * - ``SLV_SPATIAL_DIR``
     - census block groups (:mod:`slv.basemap`)
   * - ``SLV_USER_DATA_DIR``
     - ACS population, MesoWest stations, TRAX obs and point caches, PCAP events; slv also
       writes what it builds and downloads here (the TRAX caches, NOAA GML files), so the
       folder must be writable
   * - ``LINGROUP_DATA_DIR``
     - the TRAX line geometry
   * - ``SLV_DAQ_DIR``
     - Utah DAQ Picarro files, read from ``formaldehyde_methane/data/<site>/picarro_g2307/``
       under it
   * - ``SLV_SOUNDINGS_DIR``
     - SLC soundings, for PCAP events (:mod:`slv.meteorology.pcaps`)
   * - ``SLV_STILT_DIR``
     - the PYSTILT project with the footprints, read when the Jacobian is built
   * - ``LINGROUP_MEASUREMENTS_DIR``
     - the UATAQ pipeline files that the tower and TRAX records are read from; it is
       uataq's variable and overrides uataq's default location for them
   * - ``UATAQ_HOREL_DIR``
     - the Horel group's files, where uataq reads the logger that fills gaps in the TRAX
       GPS record; it is uataq's variable and overrides uataq's default location
   * - ``LAIR_INVENTORY_DIR``
     - the emission inventories behind the EPA and EDGAR priors; it is lair's variable,
       so slv has no ``SLV_`` one for it (missing, it raises ``ValueError``)
   * - ``LAIR_GML_DIR``
     - the shared copy of NOAA GML data for ``background="gml"``; a file not there is
       downloaded into ``$SLV_USER_DATA_DIR/gml`` (on a machine with network access)
   * - ``STADIA_API_KEY``
     - Stadia map tiles (``SaltLake(tiles="terrain")``)
