TRAX light-rail observations
============================

The TRAX record is a CH4 analyzer on a light-rail train, with a GPS position for every
reading. This guide follows it in the order a run needs: build and load the record,
find the pieces of it that act as receptors, run STILT on them, pair each receptor with
an observation, and hand the result to an inversion. All of it needs the TRAX data
(:doc:`../installation`) and most of it a compute node, so the blocks are not run when the
docs build.

1. The record
-------------

:func:`~slv.measurements.mobile.build_trax_obs` builds the georeferenced CH4 record from
the pipeline files, a year at a time, and returns it; it is heavy, so run it through
SLURM. :func:`~slv.measurements.mobile.load_trax_obs` loads it from the cache,
``$SLV_USER_DATA_DIR/trax/obs.parquet``, building and caching it first if it is
missing. The build tags every row (``cal_source``, ``low_pressure``) and labels each
minute with where the train was (``state``, ``indoor``, ``yard_name``), and the load
chooses what to keep:

.. code-block:: python

   from slv.measurements.mobile import load_trax_obs

   # location="on_track" (default): route, line and stopped minutes;
   # "outdoor" adds minutes parked in a yard; "all" adds indoor shed air too
   obs = load_trax_obs(location="on_track", time_range=("2024-01-01", "2025-01-01"))

``time_range`` reads one slice of the file, so a year costs seconds. The settings of the
build (the QC thresholds below) take effect only when the cache is built;
:func:`~slv.measurements.mobile.load_trax_obs` raises rather than return a record they
did not make, and ``rebuild=True`` rebuilds the cache with them.

Quality control
~~~~~~~~~~~~~~~

The build drops or repairs rows by rules whose thresholds are constants of
:mod:`slv.measurements.mobile.qc`:

* **Pressure.** A row whose cavity pressure is outside ``PRESSURE_BAND`` (135 to 145
  torr) is dropped, except manual-calibration rows inside ``LOW_PRESSURE_BAND``, which
  are kept and tagged ``low_pressure``.
* **Laser dropouts.** An atmosphere row below ``DROPOUT_CH4_PPM`` is a laser dropout,
  and the ``DROPOUT_WINDOW_MIN`` minutes either side go with it.
* **Hot rows.** Rows flagged ``-64`` (cavity temperature out of range) have a fitted
  calibration slope but a blank calibrated value; atmosphere rows among them are
  recovered as the pipeline's own calibration of the qaqc reading,
  ``(raw - CH4d_b) / CH4d_m`` (intercept and slope).
* **Calibration slope.** A calibrated row whose slope differs from the day's median by
  more than ``SLOPE_TOL`` is dropped (``apply_slope_guard``).

2. Receptors
------------

The inversion samples TRAX at 2-km segments of the network. The 50-m network points
each know their segment, and a receptor is one pass over a segment (``crossings``) or
one hour of the train parked at one spot (``dwells``). Dwells are taken out of the fixes
before the crossings are found, so a parked train does not also count as a pass.

.. code-block:: python

   import numpy as np
   from slv.measurements.mobile import (
       build_dwell_receptors,
       build_trax_receptors,
       find_dwells,
       find_segment_crossings,
       load_trax_fixes,
       load_trax_network_points,
   )

   points = load_trax_network_points(meters=True)  # 50-m points, 2-km segments
   fixes = load_trax_fixes(location="outdoor")  # on-track and yard-parked, no shed air

   dwells = find_dwells(fixes)

   # drop the fixes inside a dwell (fixes are time-sorted)
   t = fixes["Time_UTC"].to_numpy("datetime64[ns]")
   lo = np.searchsorted(t, dwells["t_start"].to_numpy("datetime64[ns]"), "left")
   hi = np.searchsorted(t, dwells["t_end"].to_numpy("datetime64[ns]"), "left")
   edge = np.zeros(len(t) + 1, int)
   np.add.at(edge, lo, 1)
   np.add.at(edge, hi, -1)
   in_dwell = np.cumsum(edge[:-1]) > 0

   crossings = find_segment_crossings(fixes[~in_dwell], points)
   hours = range(12, 17)  # local standard-time hours, the inversion's afternoon
   receptors = build_trax_receptors(crossings, points, hours=hours)
   dwell_receptors = build_dwell_receptors(fixes, dwells, hours=hours)

``receptors`` and ``dwell_receptors`` are PYSTILT release tables (a project's ``releases.csv``). Save both, with the
``crossings`` and ``dwells`` tables, in one folder per year: the tables that built the
receptors are needed again in step 4.

3. STILT
--------

The receptor tables are the input of a PYSTILT run: one simulation per ``group``, with
the footprints written into a PYSTILT project. Nothing in slv runs it; follow the
PYSTILT documentation for the batch. The observations in the next step are matched to
the footprints by the receptor's location id and time, as PYSTILT reads them back, so
run the receptor CSV that was saved, unchanged.

4. Observations
---------------

:func:`~slv.measurements.mobile.trax_receptor_observations` takes the CH4 sampled
during each receptor's pass or dwell hour and returns one observation per receptor, indexed ``(obs_location, obs_time)`` as the inversion joins
them to the footprints. The sampled window is shifted by the inlet lag only when you
pass ``lag`` (seconds, or a per-epoch table); the default ``lag=None`` applies no shift.

.. code-block:: python

   from slv.measurements.mobile import load_trax_obs, trax_receptor_observations

   ch4 = load_trax_obs(location="all", time_range=("2024-01-01", "2025-01-01"))
   mobile_obs = trax_receptor_observations(
       "receptors_2024.csv",  # the CSV the STILT run used
       crossings,
       dwells,
       ch4,
   )
   mobile_obs.to_parquet("mobile_obs.parquet")

5. The inversion
----------------

Give the file to the config, with the TRAX site in ``sites``:
``InversionConfig(sites=["wbb", "trx01"], mobile_obs="mobile_obs.parquet", ...)``. See
:doc:`inversion`.
