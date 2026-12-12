Running an inversion
====================

An :class:`~slv.inversion.config.InversionConfig` describes the run;
:func:`~slv.inversion.pipelines.build_problem` builds the fips problem from it (obs,
background, prior, Jacobian from the PYSTILT footprints, covariances), and
:func:`~slv.inversion.pipelines.run` builds it, solves it and prints a summary.
Building the Jacobian reads every footprint in the period: run it through SLURM, not
on a login node, and in the pixi environment (the default prior needs ``xesmf``;
:doc:`/getting_started/installation`). On Python 3.14 a script needs an ``if __name__ ==
"__main__":`` guard, because the workers start by forkserver.

What to set
-----------

Every field has a default; :class:`~slv.inversion.config.InversionConfig` lists them
all. These are the ones a run is about:

* ``tstart``, ``tend`` and ``flux_freq``: the period and the length of one flux
  interval (``"YS"``, ``"QS"``, ``"MS"``, ``"2W"`` or ``"D"``). The intervals are whole
  periods, so both dates must be on the frequency's boundaries (January 1 for
  ``"YS"``, the first of a quarter for ``"QS"``, the first of a month for ``"MS"``,
  Sundays two weeks apart for ``"2W"``). A config that is off them raises
  ``ValueError`` rather than leave the obs of the days outside whole periods with no
  flux to fit.
* ``sites``: the sites whose obs are fitted. A mobile site such as ``"trx01"`` also
  needs ``mobile_obs``, the receptor observations made in the :doc:`TRAX guide <trax>`.
* ``stilt_project`` (default ``$SLV_STILT_DIR``) and ``variant``: the PYSTILT project
  that holds the footprints, and which of its variants. Set ``variant`` explicitly.
* ``background`` and ``prior``: the inversion fits the enhancement over a background,
  ``"rolling"`` (the hourly rolling 1st-percentile baseline of each stationary site,
  averaged over them), ``"gml"`` (a curve fitted to NOAA GML discrete samples, read from
  ``$LAIR_GML_DIR`` or downloaded into ``$SLV_USER_DATA_DIR/gml``) or ``"ct_stilt"`` (a
  CT-STILT CSV given in ``background_kwargs``); the prior is ``"epa"``, ``"edgar"`` or
  ``"constant"``. ``background_kwargs`` and ``prior_kwargs`` go to their loaders.
* ``subset_hours``, ``filter_pcaps`` and ``aggregate_obs``: which obs are kept and how
  they are averaged (local afternoon hours, outside PCAP events, daily means by
  default). A day is a local day, in standard time from ``utc_offset``, wherever the
  inversion groups obs by day (the daily mean, the mismatch's day, daily bias offsets,
  ``filter_spikes``), so a local afternoon that crosses midnight UTC stays one day. A
  daily mean is labeled by the UTC time its local day starts (07:00 at UTC-7).
* ``cache`` and ``workers``: where components are cached, and how many
  workers read the obs and build the Jacobian. A second run that changes only, say,
  ``prior_base_std``, or the prior itself, reuses the obs and the Jacobian.

.. ipython:: python
   :okwarning:

   from slv.inversion import InversionConfig

   config = InversionConfig(
       tstart="2016-01-01",
       tend="2017-01-01",
       flux_freq="MS",
       sites=["wbb"],
       aggregate_obs="1D",
       background="rolling",
       prior="epa",
       variant="hrrr",
       cache="./cache",
       workers=30,
   )
   [str(b.left.date()) for b in config.flux_time_bins][:3]

A footprint reaches back from its receptor by the run length of the STILT project
(``n_hours``, 24 h by default), and its hours before ``tstart`` fall in no flux interval.
The inversion drops the obs within that length after ``tstart``, so no obs is fit to a
model that sees only part of its footprint.

An obs the model cannot simulate is dropped before the solve, and the run prints how
many: one with no background, and one whose receptor has no footprint (its STILT
simulation was not run, or failed). A receptor whose footprint is empty, because its
particles left the domain, keeps its obs: it saw no emissions.

Errors
------

The solve weighs the prior against the obs by two covariances.

**The prior error.** Each cell's standard deviation is ``prior_base_std +
prior_std_frac * prior`` (umol/m2/s), so a cell with more prior flux is allowed a larger
error. The errors of two cells are correlated by ``exp(-d / scale)``: in time with
``prior_time_scale`` (``"32d"``, so one month's error mostly carries into the next), and
in space with ``prior_spatial_scale`` (km, along the great circle between cell centers).
The two factors multiply, and the covariance is kept as the two factors, not as one
matrix over every cell and month.

**The model-data mismatch.** The error of each obs is the sum of independent components,
each a variance added to the diagonal and, for the correlated ones, a correlation between
obs of one site:

.. list-table::
   :header-rows: 1

   * - Component
     - What it stands for
     - Its error
   * - ``part``
     - the finite number of particles in the footprint
     - a fixed std, independent between obs
   * - ``instr``
     - the instrument
     - a std by organization, independent between obs
   * - ``aggr``
     - spatial representativeness of an obs for its grid cell
     - a fixed std, constant correlation within a site and day
   * - ``subhour``
     - temporal representativeness: the hour-mean footprint cannot see the structure within the hour
     - ``fraction`` times each obs's own within-hour std, independent between obs
   * - ``bg``
     - the background
     - a fixed std, correlated across days with a 7-day time scale (``shared`` makes it one
       error for every site at a time)
   * - ``transport``
     - transport and representation, growing with the footprint
     - ``fraction`` times a per-obs scale (``scale_on``: ``"footprint"``, ``"obs"`` or
       ``"prior"``), correlated over ``scale`` within a day

The defaults are ``slv.inversion.mdm.DEFAULT_MDM_CONFIG``; ``mdm_config`` overrides
a parameter of a component, by name, and keeps the component's other defaults. An
unknown component or parameter raises ``ValueError``. The defaults were calibrated on
daily means (``aggregate_obs="1D"``), and a change to them changes the cache key of the
mismatch alone.

.. ipython:: python
   :okwarning:

   from slv.inversion import InversionConfig

   cfg = InversionConfig(mdm_config={"bg": {"std": 0.02}})
   {c["name"]: c.get("std") for c in cfg.mdm_components}["bg"]
   [c["name"] for c in cfg.mdm_components]

``gamma`` divides the obs error covariance, so the std by the square root of ``gamma``;
it is the one knob for scaling every component at once.

Bias offsets
------------

An offset can be solved for with the fluxes: ``bias_std`` adds a bias block to the
state, one offset per interval that has obs. The offset is added to the modeled value
of every obs in its interval (its column in the forward operator is 1), so a positive
offset means the model was low. The interval is the flux interval unless ``bias_freq`` says otherwise, and with the
default ``bias_grouping`` the offset is shared by every site (``"site"`` and
``"site_group"`` give each site or organization its own). ``bias_std`` is one prior std
for every offset, or a Series of std by the local date each interval starts on; the
offsets are independent of one another. One offset a day under monthly fluxes, shared
by a tower and a mobile site, with a prior std that differs by day:

.. ipython:: python
   :okwarning:

   import pandas as pd
   from slv.inversion import InversionConfig

   days = pd.date_range("2016-01-01", "2016-12-31", freq="D")
   std = pd.Series(0.010, index=days)  # ppm; e.g. larger on the days you trust less

   config = InversionConfig(
       tstart="2016-01-01",
       tend="2017-01-01",
       flux_freq="MS",
       sites=["wbb", "trx01"],
       aggregate_obs="1D",
       bias_freq="D",
       bias_std=std,
   )
   len(config.bias_time_bins)

Every interval that has obs needs a std, or ``build_problem`` raises and names the
intervals that have none: fill them (with a typical value, say) or drop their obs.
Entries for intervals without obs are ignored. The intervals are whole ``bias_freq``
periods of local standard time from ``tstart`` to ``tend``, which must be on its
boundaries as for ``flux_freq`` (any day for ``"D"``); ``config.bias_time_bins`` lists
them in UTC (a local day is 07:00 to 07:00 UTC at UTC-7), and each offset is labeled by
its interval's start in UTC.

Running it
----------

This needs the footprints, so it is not run when the docs build. ``run`` returns a fips
:class:`~fips.Posterior`. The parts used most:

.. code-block:: python

   from slv.inversion import run

   post = run(config)

   post.estimate.to_series("flux")  # the posterior flux, by time and cell
   post.estimate.to_series("bias")  # the offsets, when bias_std is set
   post.problem.prior  # the prior, a fips Vector
   post.modeled_obs.to_series("concentration")  # H x plus the background, at the obs
   post.reduced_chi2, post.dofs  # the fit and the information the obs hold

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

``build_problem(config)`` stops before the solve and returns the problem, and the
``plot_inputs``, ``plot_results`` and ``plot_diagnostics`` settings choose which
figures :func:`~slv.inversion.pipelines.run` draws.

With the coverage filter on, ``post.problem`` holds only the cells that were solved for;
the problem ``build_problem`` returned holds all of them.

**Totals and units.** The flux is in umol/m2/s. :func:`slv.inversion.report.summarize`
prints the fit and the domain totals; the totals are the flux of each cell integrated over
its area and each flux interval's duration, in ``output_units`` (Gg by default, so Gg
per month for ``flux_freq="MS"``), summed over every cell, a cell the coverage filter
left out at its prior. :func:`~slv.inversion.report.domain_totals` returns the same two
series (prior and posterior, by interval), and
:func:`~slv.inversion.report.run_metrics` the numbers a sweep tabulates, among them
``prior_total_Gg_per_yr`` and ``posterior_total_Gg_per_yr``: the mass emitted from
``tstart`` to ``tend`` over that period in years of 365.25 days, which does not depend on
``flux_freq`` or ``output_units``.

What a result records
^^^^^^^^^^^^^^^^^^^^^

``run`` records the versions of slv, fips, pystilt, lair and uataq that solved the
inversion, and the whole config, in ``post.attrs``: a dict of strings, with the keys
``slv_version``, ``fips_version``, ``pystilt_version``, ``lair_version``,
``uataq_version`` and ``config`` (the config as JSON, every field). A package installed from a git checkout (editable: ``uv sync``,
``pip install -e``) records ``git describe`` of the checkout (``v2026.11.2-106-gbf35bd45``,
with ``-dirty`` for uncommitted edits), so the record names the code that ran even when
the checkout was pulled after its last install; any other install records its version
as a tag (``v2026.11.2``). :func:`slv.inversion.provenance.record` makes the same dict from a
config:

.. ipython:: python
   :okwarning:

   import json
   from slv.inversion.provenance import record

   attrs = record(config)
   sorted(attrs)
   fields = json.loads(attrs["config"])
   fields["flux_freq"]
   config_again = InversionConfig(**fields)  # the config again

With a solved ``post``, ``post.attrs["slv_version"]`` reads one. The versions are not
part of the cache keys or of a config's id, so recording them changes neither.

Saving a result
---------------

A posterior pickles: ``pickle.dump(post, file)`` saves it and ``pickle.load`` brings it
back. ``attrs`` is slv's own attribute on the fips ``Posterior`` (fips gives it none), so
pickling drops it, and so does ``post.with_gamma(...)``. To keep it, write the estimate
and the attrs to a netCDF file, where the keys become attributes of the estimate:

.. code-block:: python

   est = post.estimate.to_xarray()  # a DataArray, or a Dataset with several blocks
   est.attrs.update(post.attrs)
   est.to_netcdf("estimate.nc")

``xarray.open_dataset("estimate.nc")`` reads it back; a DataArray's attributes are those
of its variable in the file (``xarray.open_dataset("estimate.nc")["flux"].attrs``). The
file holds the estimate only: the prior, the obs and the covariances are rebuilt by
``build_problem(config)`` from the config in the attrs.

Next: :doc:`sweeps`.
