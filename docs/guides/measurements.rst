Measurements
============

Tower concentrations
--------------------

:func:`~slv.measurements.load_concentrations` returns one long table for the sites you
ask for: each site's instruments are read at the calibrated level through ``uataq``
(Utah DAQ Picarro files from ``$SLV_DAQ_DIR``), and the concentration columns are
renamed to the pollutant. The site names and their coordinates are those of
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

Background
----------

An inversion fits the enhancement over a background, chosen by the
:class:`~slv.inversion.config.InversionConfig` field ``background``: ``"rolling"`` (the
hourly rolling 1st-percentile baseline of each stationary site, averaged over them),
``"gml"`` (a curve fitted to NOAA GML discrete samples, read from ``$LAIR_GML_DIR`` or
downloaded into ``$SLV_USER_DATA_DIR/gml``) or ``"ct_stilt"`` (a CT-STILT CSV given in
``background_kwargs``). The :doc:`inversion guide <inversion>` shows where to set it.

PCAP filtering
--------------

:mod:`slv.meteorology.pcaps` finds persistent cold-air pool (PCAP) events from the valley
heat deficit of the Salt Lake City soundings: a deficit above ``DEFAULT_THRESHOLD`` (MJ
m⁻²) for at least ``DEFAULT_MIN_PERIODS`` sounding periods. The soundings are read from
``$SLV_SOUNDINGS_DIR``, and the events are cached in ``$SLV_USER_DATA_DIR``.
:func:`~slv.measurements.load_concentrations` drops the obs inside an event with
``filter_pcaps=True``; the inversion's config has the same switch, on by default.
