Sweeps
======

:class:`~slv.inversion.sweep.Sweep` runs one inversion per combination of the listed
values, sharing the cache, and collects the fit metrics. Any
:class:`~slv.inversion.config.InversionConfig` field can be swept except those that do
not change the result (the cache, the STILT project, ``num_processes``, the plot and
tiler settings): a sweep over one raises ``ValueError``.

The grid
--------

.. ipython:: python
   :okwarning:

   import tempfile
   from slv.inversion import InversionConfig, Sweep

   base = InversionConfig(
       tstart="2016-01-01", tend="2017-01-01", flux_freq="MS", variant="hrrr"
   )
   cache = tempfile.mkdtemp()
   sweep = Sweep(
       cache=cache,
       base_config=base,
       prior_base_std=[0.01, 0.02],
       gamma=[1.0, 3.0],
   )
   len(sweep)

Running it
----------

On one machine, ``run`` solves each config, in ``num_processes`` parallel workers. This needs
the footprints, so it is not run when the docs build.

.. code-block:: python

   results = sweep.run(results_dir="./sweep", num_processes=4)
   results.best()  # reduced chi^2 within 0.1 of 1

A job array solves one config per task. ``num_processes=0`` writes the grid
(``sweep_grid.json``) without running anything, and
:func:`~slv.inversion.sweep.run_sweep_job` runs the config at index
``$SLURM_ARRAY_TASK_ID`` of it in each task (``run_sweep_job(results_dir, index=N)``
takes the place of the variable, so the same script runs without SLURM). A second sweep into
the same ``results_dir`` adds its configs to the grid after the ones already there, so
the array tasks of the first still read their own configs.

.. code-block:: python

   sweep.run(results_dir="./sweep", num_processes=0)

.. code-block:: bash

   # job.sh, submitted as: sbatch --array=0-3 job.sh
   python -c "from slv.inversion.sweep import run_sweep_job; run_sweep_job('./sweep')"

Reading the results
-------------------

Each finished config adds a row to ``sweep_results.csv`` in the results folder.
:class:`~slv.inversion.sweep.SweepResults` reads it: ``best`` picks the configs whose
reduced chi-square is near 1, and ``failed``, ``stability``, ``sensitivity`` and the
``plot_*`` methods say what the grid shows. ``Sweep.get_posterior(config_id)`` solves
one config again.

Every row also has the versions of slv, fips, pystilt, lair and uataq that made it, in
the columns ``slv_version``, ``fips_version`` and so on. A config's id holds no
version, so ``resume=True`` skips a finished config whichever release made it; the
columns say which. Rows from a CSV written before the columns existed have none.

The flux totals are rates in Gg per year, ``prior_total_Gg_per_yr`` and
``posterior_total_Gg_per_yr``: the mass emitted from ``tstart`` to ``tend``, divided by
that period in years of 365.25 days. They do not depend on ``flux_freq`` or
``output_units``, so a sweep over either compares like numbers, and
``flux_change_pct`` is their relative change.
