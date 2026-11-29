Usage
=====

A map of the valley
-------------------

:class:`~slv.basemap.SaltLake` makes a cartopy map of the valley; each ``add_*``
method adds a layer and returns the map, so calls chain.

.. code-block:: python

   from slv.basemap import SaltLake

   m = (
       SaltLake(tiles="terrain")  # Stadia stamen_terrain; needs $STADIA_API_KEY
       .add_population()  # block-group density with a colorbar panel
       .add_trax(lines="RG")  # red and green lines
       .add_sites(["wbb", "ldf", "hdp"], labels={"wbb": "UOU"})
       .add_mesowest()
       .add_legend()
       .add_locator_map()
       .add_north_arrow()
   )
   m.fig.savefig("slv.png", dpi=300)

``tiles=None`` draws without tiles (no network). Pass ``ax=`` to draw on an existing
cartopy axes, and your own data to any ``add_*`` method in place of the defaults.

Measurements
------------

.. code-block:: python

   from slv.measurements import aggregate_obs, load_concentrations

   obs = load_concentrations(
       "CH4", sites=["wbb", "hdp"], time_range=("2024-01-01", "2024-02-01")
   )
   hourly = aggregate_obs(obs, freq="1h")

A methane inversion
-------------------

An :class:`~slv.inversion.config.InversionConfig` describes the run;
:func:`~slv.inversion.pipelines.build_problem` builds the fips problem from it (obs,
background, prior, Jacobian from the PYSTILT footprints, covariances), and
:func:`~slv.inversion.pipelines.run` builds it, solves it and prints a summary.
Components are cached under ``cache`` keyed on the settings they depend on, so a
second run that changes only, say, ``prior_base_std`` reuses the obs and the Jacobian.
The keys also see the input files: the CT-STILT CSV (``background_kwargs``) and
``mobile_obs`` by their size and modification time, and the STILT projects by how many
of the selected receptors have a footprint and which settings folder they are read
from. A CSV rewritten in place, or simulations run since the last run, rebuild what
depends on them; a cache keyed by path alone could not see either.
An obs the model cannot simulate is dropped before the solve, and the run prints how
many: one with no background, and one whose receptor has no footprint (its STILT
simulation was not run, or failed). A receptor whose footprint is empty, because its
particles left the domain, keeps its obs: it saw no emissions.

.. code-block:: python

   from slv.inversion import InversionConfig, run

   config = InversionConfig(
       tstart="2016-01-01",
       tend="2024-01-01",
       flux_freq="MS",
       sites=["wbb"],
       aggregate_obs="1D",
       background="rolling",
       prior="epa",
       variant="hrrr",
       cache="./cache",
       num_processes=30,
   )
   post = run(config)  # a fips Posterior

   post.estimate["flux"].to_series()  # the posterior flux by time and cell
   post.problem.prior["flux"]  # the prior, a fips Vector

   # W is a fips Operator with one row per aggregate and one column per state element;
   # this one is the mean flux over every cell and month
   import fips
   import numpy as np
   import pandas as pd

   prior = post.problem.prior
   W = fips.Operator(
       np.full((1, len(prior)), 1 / len(prior)),
       fips.Space({"mean": pd.Index(["all"], name="region")}),
       prior.space,
   )
   post.cov(W)  # the posterior covariance of the aggregates in W, here 1 x 1

The flux intervals are whole ``flux_freq`` periods from ``tstart`` to ``tend``, so both
must be on its boundaries: January 1 for ``"YS"``, the first of a quarter for ``"QS"``,
the first of a month for ``"MS"``, Sundays two weeks apart for ``"2W"``. A config that
is off them raises ``ValueError`` rather than leave the obs of the days outside whole
periods with no flux to fit.

A footprint reaches back from its receptor by the run length of the STILT project
(``n_hours``, 24 h by default), and its hours before ``tstart`` fall in no flux interval.
The inversion drops the obs within that length after ``tstart``, so no obs is fit to a
model that sees only part of its footprint.

An offset can be solved for with the fluxes: ``bias_std`` adds a bias block to the
state, one offset per interval that has obs, which adds to every obs in its interval.
The interval is the flux interval unless ``bias_freq`` says otherwise, and with the
default ``bias_grouping`` the offset is shared by every site (``"site"`` and
``"site_group"`` give each site or organization its own). ``bias_std`` is one prior std
for every offset, or a Series of std by interval start; the offsets are independent of
one another. One offset a day under monthly fluxes, shared by a tower and a mobile site,
with a prior std that differs by day:

.. code-block:: python

   import pandas as pd

   days = pd.date_range("2016-01-01", "2023-12-31", freq="D")
   std = pd.Series(0.010, index=days)  # ppm; e.g. larger on the days you trust less

   config = InversionConfig(
       tstart="2016-01-01",
       tend="2024-01-01",
       flux_freq="MS",
       sites=["wbb", "trx01"],
       aggregate_obs="1D",
       bias_freq="D",
       bias_std=std,
   )

Every interval that has obs needs a std, or ``build_problem`` raises and names the
intervals that have none: fill them (with a typical value, say) or drop their obs.
Entries for intervals without obs are ignored. The intervals are whole ``bias_freq``
periods from ``tstart`` to ``tend``, which must be on its boundaries as for
``flux_freq`` (any day for ``"D"``); ``config.bias_time_bins`` lists them, and each
offset is labeled by its interval's start. The posterior offsets are
``post.estimate.to_series("bias")``.

Building the Jacobian reads every footprint in the period: run it through SLURM, not
on a login node.

Which code made a result
~~~~~~~~~~~~~~~~~~~~~~~~

``run`` records the versions of slv, fips, pystilt, lair and uataq that solved the
inversion, and the whole config, in ``post.attrs``: a dict of strings, with the keys
``slv_version``, ``fips_version``, ``pystilt_version``, ``lair_version``,
``uataq_version`` and ``config`` (the config as JSON, every field except the map
tiler). The versions are those of the installed packages; for an editable install
(``uv sync``, ``pip install -e``) that is the version at the last install, so reinstall
after a new tag.

.. code-block:: python

   post.attrs["slv_version"]  # e.g. "2026.11.1"
   import json
   fields = json.loads(post.attrs["config"])
   fields["prior_base_std"]

   # the same keys as netCDF attributes of the estimate
   est = post.estimate.to_xarray()  # a DataArray, or a Dataset with several blocks
   est.attrs.update(post.attrs)
   est.to_netcdf("estimate.nc")

   config = InversionConfig(**fields)  # the config again

``attrs`` is slv's own attribute on the fips ``Posterior`` (fips gives it none), so
pickling a posterior drops it, and so does ``post.with_gamma(...)``: write it out beside
the result, as above, when you save one. A DataArray's attributes are those of its
variable in the file (``xarray.open_dataset("estimate.nc")["flux"].attrs``).

The versions are not part of the cache keys or of a config's id, so recording them
changes neither.

Sweeping hyperparameters
------------------------

:class:`~slv.inversion.sweep.Sweep` runs one inversion per combination of the listed
values, sharing the cache, and collects the fit metrics.

.. code-block:: python

   from slv.inversion import Sweep

   sweep = Sweep(
       cache="./cache",
       base_config=config,
       prior_base_std=[0.01, 0.02],
       gamma=[1.0, 3.0],
   )
   results = sweep.run(results_dir="./sweep", n_jobs=4)
   results.best()  # reduced chi^2 within 0.1 of 1

For a SLURM job array, write the grid with ``sweep.run(results_dir, n_jobs=0)`` and
call :func:`~slv.inversion.sweep.run_sweep_job` in each array task; it runs the config
at ``$SLURM_ARRAY_TASK_ID``. A second sweep into the same ``results_dir`` adds its
configs to the grid after the ones already there, so the array tasks of the first still
read their own configs.

Every row of ``sweep_results.csv`` also has the versions of slv, fips, pystilt, lair and
uataq that made it, in the columns ``slv_version``, ``fips_version`` and so on. A config's
id holds no version, so ``resume=True`` skips a finished config whichever release made it;
the columns say which. Rows from a CSV written before the columns existed have none.

The flux totals are rates in Gg per year, ``prior_total_Gg_per_yr`` and
``posterior_total_Gg_per_yr``: the mass emitted from ``tstart`` to ``tend``, divided by
that period in years of 365.25 days. They do not depend on ``flux_freq`` or
``output_units``, so a sweep over either compares like numbers, and
``flux_change_pct`` is their relative change. (Before this, the columns were
``prior_flux_mean``, ``posterior_flux_mean`` and ``posterior_flux_std``, the mean and
standard deviation over the flux intervals of each interval's total, in the units of
``output_units`` per interval; rename them or rerun to compare with a newer sweep.)

TRAX receptors
--------------

The TRAX light-rail record becomes STILT receptors: one multi-point receptor per pass
over a 2-km track segment, and one point receptor per hour a train sits parked.

.. code-block:: python

   from slv.measurements.mobile import (
       build_dwell_receptors,
       build_trax_receptors,
       find_dwells,
       find_segment_crossings,
       load_trax_fixes,
       load_trax_network_points,
   )

   points = load_trax_network_points(meters=True)  # 50-m points, 2-km segments
   fixes = load_trax_fixes(location="outdoor")

   dwells = find_dwells(fixes)
   crossings = find_segment_crossings(fixes, points)  # drop the dwell fixes first
   receptors = build_trax_receptors(crossings, points, hours=range(12, 17))
   dwell_receptors = build_dwell_receptors(fixes, dwells, hours=range(12, 17))

``find_segment_crossings``, ``build_trax_receptors`` and ``label_dwell_site`` take the
network points in any CRS: ``load_trax_network_points()`` (longitude and latitude) and
``load_trax_network_points(meters=True)`` (UTM 12 N) give the same crossings and receptors.
Points with no CRS raise a ``ValueError``.

The observation for each receptor comes from
:func:`~slv.measurements.mobile.receptor_obs.trax_receptor_observations`, and the
inversion reads them through ``InversionConfig(mobile_obs=...)``.
