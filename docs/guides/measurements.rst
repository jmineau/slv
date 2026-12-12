Measurements
============

Tower concentrations
--------------------

:func:`~slv.measurements.load_concentrations` returns one long table for the sites you
ask for: each site's instruments are read through ``uataq`` (Utah DAQ Picarro files from
``$SLV_DAQ_DIR``), and the concentration columns are renamed to the pollutant. An
instrument is read at the calibrated level, or at qaqc when its class in
:mod:`slv.measurements.instruments` sets ``calibrated = False`` (an LGR UGGA with no
calibrated product, ``lgr_ugga_manual_cal``, which then gives uncalibrated values). The site names and their coordinates are those of
:func:`~slv.measurements.load_site_config` and
:func:`~slv.measurements.get_site_coordinates`. The data must be reachable (see
:doc:`/getting_started/installation`), so this block is not run when the docs build.

.. code-block:: python

   from slv.measurements import load_concentrations

   obs = load_concentrations(
       "CH4", sites=["wbb", "hdp"], time_range=("2024-01-01", "2024-02-01")
   )

``valid_range`` and ``valid_flags`` set what counts as a good value, ``subset_hours``
keeps local standard-time hours, and ``filter_pcaps=True`` drops the obs taken during
persistent cold-air pool events (below). An instrument whose files are missing is
skipped with a warning.

Aggregation
-----------

:func:`~slv.measurements.aggregate_obs` bins the table in time, per site. ``freq`` is a
fixed frequency (``"15min"``, ``"1h"``, ``"1D"``) or a calendar one (``"W"``);
``stationary_min_fraction`` drops a bin an instrument filled less than that share of.
Where the table has ``Time_local`` (as ``load_concentrations`` gives it), fixed bins
follow local time, as the inversion's do: a ``"1D"`` bin is a local day, labeled by its
UTC start. Mobile rows (TRAX) are not binned: ``freq`` raises for them.

.. ipython:: python

   import numpy as np
   import pandas as pd
   from slv.measurements import aggregate_obs

   times = pd.date_range("2024-01-01", periods=48 * 60, freq="1min")
   obs = pd.DataFrame(
       {
           "Time_UTC": times,
           "site": "wbb",
           "instrument": "lgr_ugga",
           "CH4": 2.0 + 0.01 * np.sin(np.arange(len(times)) / 200),  # ppm
       }
   )
   aggregate_obs(obs, freq="1D")

PCAP filtering
--------------

:mod:`slv.meteorology.pcaps` finds persistent cold-air pool (PCAP) events from the valley
heat deficit of the Salt Lake City soundings: a deficit above ``DEFAULT_THRESHOLD`` (MJ
m⁻²) for at least ``DEFAULT_MIN_PERIODS`` sounding periods. The soundings are read from
``$SLV_SOUNDINGS_DIR``, and the events are cached in ``$SLV_USER_DATA_DIR``.
:func:`~slv.measurements.load_concentrations` drops the obs inside an event with
``filter_pcaps=True``; the inversion's config has the same switch, on by default.

Surface weather
---------------

:func:`~slv.meteorology.mesowest.station_hourly` reads the hourly record of one MesoWest
station, indexed by ``Time_UTC``, from the archives staged under
``$SLV_USER_DATA_DIR/mesowest``. The common columns get plain names (``wind_speed``,
``wind_direction``, ``air_temp``, ...), and the wind direction is that of the hourly
vector-mean wind. :func:`~slv.meteorology.mesowest.load_station_metadata` lists the
stations there, and :func:`~slv.meteorology.mesowest.wind_sector` labels directions by
compass sector. The block needs the staged files, so it is not run when the docs build.

.. code-block:: python

   from slv.meteorology.mesowest import station_hourly, wind_sector

   wbb = station_hourly(
       "WBB", columns=["wind_speed", "wind_direction"], time_range=("2024-01-01", None)
   )
   wbb["sector"] = wind_sector(wbb["wind_direction"], n_sectors=8)
