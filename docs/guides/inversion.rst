Running an inversion
====================

An :class:`~slv.inversion.config.InversionConfig` describes the run;
:func:`~slv.inversion.pipelines.build_problem` builds the fips problem from it (obs,
background, prior, Jacobian from the PYSTILT footprints, covariances), and
:func:`~slv.inversion.pipelines.run` builds it, solves it and prints a summary.
Building the Jacobian reads every footprint in the period: run it through SLURM, not
on a login node, and in the pixi environment (the default prior needs ``xesmf``;
:doc:`../installation`). On Python 3.14 a script needs an ``if __name__ ==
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
* ``background`` and ``prior``: ``"rolling"``, ``"gml"`` or ``"ct_stilt"``, and
  ``"epa"``, ``"edgar"`` or ``"constant"``; ``background_kwargs`` and ``prior_kwargs``
  go to their loaders.
* ``subset_hours``, ``filter_pcaps`` and ``aggregate_obs``: which obs are kept and how
  they are averaged (local afternoon hours, outside PCAP events, daily means by
  default).
* ``cache`` and ``num_processes``: where components are cached, and how many
  workers read the obs and build the Jacobian. A second run that changes only, say,
  ``prior_base_std`` reuses the obs and the Jacobian.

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
       num_processes=30,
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

Running it
----------

This needs the footprints, so it is not run when the docs build.

.. code-block:: python

   from slv.inversion import run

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

``build_problem(config)`` stops before the solve and returns the problem, and the
``plot_inputs``, ``plot_results`` and ``plot_diagnostics`` settings choose which
figures :func:`~slv.inversion.pipelines.run` draws. Domain totals and fit metrics are
in :mod:`slv.inversion.report`.

Next: :doc:`bias-and-provenance` and :doc:`sweeps`.
