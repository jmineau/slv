Contributing
============

Contributions are welcome. `CONTRIBUTING.md <https://github.com/jmineau/slv/blob/main/CONTRIBUTING.md>`_
explains how to set up a development environment, run the checks, what each CI workflow
does, and how a pull request and a release go.
`AGENTS.md <https://github.com/jmineau/slv/blob/main/AGENTS.md>`_ is the short guide for
contributors and coding agents: the rules the code keeps, the commands, and the gotchas.
This page holds the longer notes it points to: the module layout, the inversion package
and its component cache, how the docs are written and generated, and a note on the tests.

This project is developed with the help of AI coding agents, directed and
reviewed by the maintainer, who owns the design and the science. If you
contribute with an agent, ``AGENTS.md`` at the repository root is the
orientation file it should read.

Module layout
-------------

::

    src/slv/
      __init__.py        version metadata and get_data_dir(env_var)
      domain.py          the inversion domain (XMIN/XMAX/YMIN/YMAX, BBOX, EXTENT) and GPS bounds
      basemap.py         SaltLake, the valley map with chainable add_* layers, and its loaders
      measurements/      tower concentrations, aggregation, background, sites, instruments, pollutants
        mobile/          TRAX and the Wyoming mobile lab (its docstring lists each module)
      emissions/         the CH4 point sources
      meteorology/       MesoWest stations and PCAP events (import the submodules explicitly)
      inversion/         the inversion package, below
    tests/               pytest
    docs/                Sphinx
    pixi.lock            the environment with xesmf, locked ([tool.pixi] in pyproject.toml)

Packaged data (CSVs, GeoJSON) sits beside the module that reads it. Nothing reads a
data root when it is imported (``USER_DIR`` and the loaders resolve theirs on use), so
slv imports without the data environment variables, as CI needs.

``slv.__init__`` is intentionally small (just ``get_data_dir`` and the version
metadata). The subpackages are the API surface:

.. code-block:: python

   from slv.domain import BBOX, EXTENT, XMIN, XMAX, YMIN, YMAX
   from slv.basemap import SaltLake
   from slv.measurements import aggregate_obs, load_concentrations, get_site_coordinates
   from slv.emissions import load_point_sources

The base install is enough for ``domain``, ``basemap``, ``measurements`` and
``emissions``; the ``inversion`` extra unlocks ``slv.inversion`` (it depends on
``fips[viz]`` and ``pystilt``).

The inversion package
---------------------

This section holds everything about the inversion package's layout, exports, cache
and pipeline internals, in one place.

::

    src/slv/inversion/
      config.py        InversionConfig, the dataclass every step reads; state_grid
      pipelines.py     the get_* components, build_problem(config) and run(config)
      jacobian.py      STILT footprints to Jacobian rows: simulation selection, footprint key
      cache.py         the component cache (fips_cache), below
      _once.py         one_run / once: what two steps of one build_problem need is made once
      mdm.py           the model-data mismatch components and their defaults
      coverage.py      the state cells the Jacobian covers
      priors.py        the prior fluxes
      covariances.py   the prior error and MDM covariances
      data.py          the tower and TRAX obs and their within-hour std
      background.py    the background CH4: rolling baseline, NOAA GML or CT-STILT
      report.py        every number a run reports (run_metrics: domain totals, fit
                       metrics), summarize and the report figures
      viz.py           flux maps and obs time series
      sweep.py         Sweep / run_sweep_job / SweepResults: hyperparameter sweeps
      provenance.py    the package versions and config a result records

What ``slv.inversion`` exports:

.. code-block:: python

   from slv.inversion import (
       InversionConfig, build_problem, run,
       Sweep, run_sweep_job, SweepResults,
   )

The component cache
~~~~~~~~~~~~~~~~~~~

``@fips_cache`` (``inversion/cache.py``) writes each component to
``{cache_dir}/.fips/{version_tag}/{component}/{hash}.pkl``. ``version_tag`` is the
``git describe`` rev of the editable fips and pystilt checkouts (``_version_tag`` and
``_pkg_rev``), so committing or editing those packages busts the cache automatically,
with no reinstall. A copy under ``site-packages`` (the uv ``.venv``, which sits inside
the slv repo, or the pixi env) uses its metadata version instead, written as the
release's tag (``v0.1.0b9``): ``git describe`` there would answer with slv's rev, and a
release names the same folder installed or checked out.

``build_problem`` raises when the prior's cells and the Jacobian's columns differ (stale
caches after a grid change; ``coverage.check_state_cells``).

Components other than the Jacobian also hash the *release* of lair and uataq
(``DEFAULT_COMPONENT_PACKAGES``, ``_release``: an editable checkout's static pyproject
version or latest git tag, else the installed version). A release, not an edit, rebuilds the
obs, prior, MDM and constant.

Input files are keyed by more than their path, so one rebuilt in place re-keys:
``mobile_obs_key`` and ``background_kwargs_key`` (the CT-STILT ``csv_path``) are path +
size + mtime
(``cache.file_key``), and the Jacobian and MDM pass ``fips_cache(..., key=...)`` the
footprints they use (``_footprint_key``: per project, the footprint settings folder and
how many selected receptors have a footprint, then ``location_site_map`` when it is
set, since the Jacobian's rows are named through it), so it lists the project on every
cached run.

The cache key does not hold slv's own rev (so a change to slv's component-building
logic is forced with ``config.cache_overwrite``, or re-keyed by bumping its number in
``DEFAULT_COMPONENT_REVISIONS``, as AGENTS.md says). When you cut a version, reinstall
the editable packages (``uv sync`` or ``pip install -e``) so that ``importlib.metadata``
matches the source: this does not affect the cache key but keeps ``pip show`` and
other version consumers honest.

Notes on the pipeline
~~~~~~~~~~~~~~~~~~~~~

- Mobile (TRAX) obs are keyed by PYSTILT location_id, not site. Anything keyed by
  site must resolve through ``data.obs_sites`` (receptor -> the single
  mobile site in ``config.sites``); the MDM and the bias Jacobian do. The rolling
  background uses stationary sites only (``split_sites``; override with
  ``background_kwargs={"background_sites": [...]}``) and each obs takes its hour's
  value; ``get_slv_subhour_std`` skips mobile sites.
- ``get_flux_jacobian`` is the cached (``forward_operator``) flux Jacobian; the bias
  block (``get_bias``, one offset per group that has obs, on ``config.bias_time_bins``;
  its prior std from ``get_bias_std``) is rebuilt every run and not cached, so no
  component key holds the bias fields. A receptor with an empty footprint is a row of zeros; the obs of a receptor
  with no footprint are dropped in ``build_problem``.
- ``build_problem`` drops the obs of an interval with fewer than ``min_obs_per_interval``
  after it has dropped the obs without a background or a footprint, so the count is of the
  obs the problem has. The MDM is built on those obs and keys on the threshold; the
  constant is built from every obs and does not.
- ``InversionConfig.__post_init__`` validates flux_freq, bias_grouping, bias_freq,
  background, prior, mdm_config and domain; setting any field drops the cached derived
  values. Setting ``bias_std`` (at construction or later) checks it and turns a dict or
  Series into a float Series by interval start, so a sweep grid's JSON gives it back.
- ``sweep.config_id`` hashes every scientific field by name, so adding, renaming or
  removing a config field changes every id: a sweep resumed after such a change runs
  its configs again.
- ``InversionConfig.mdm_config`` keys must be names in ``DEFAULT_MDM_CONFIG`` (part,
  instr, aggr, subhour, bg, transport); ``get_mdm_comp_configs`` raises on anything
  else. Retired keys (``transport_pbl``, ``transport_wind``) used to be ignored
  silently, leaving the MDM cache hash unchanged. A component's parameters are checked
  too: a misspelled one (``fracton``) raises instead of running the default.
- A mobile site's obs come only from ``config.mobile_obs`` (``load_mobile_obs``);
  ``get_slv_observations`` raises without it. Tower-only runs need no TRAX data.
- ``build_problem`` runs inside ``_once.one_run``, and ``once(key, make)`` makes what two
  steps both need once: the tower CH4 record the obs, the within-hour std and the rolling
  background read (``data._load_tower_ch4`` reads every hour; each keeps its own hours and
  PCAP filter) and the PYSTILT project selection the footprint keys and the
  Jacobian read (``jacobian._select_simulations``, ``_project_footprints``). Outside a run
  every call makes its own, so the ``get_*`` functions still work on their own. A new
  shared step needs a key that names every argument its result depends on.
- ``InversionConfig.stilt_project`` defaults to ``SLV_STILT_DIR`` if set and not empty, else
  ``None``: the config still builds (docs examples, tests), and opening the projects
  (``stilt_projects``, the Jacobian build) raises ``ValueError`` naming the variable.
- ``load_epa_prior`` reads EPA's express product either way
  (``EPAv2(express=True, scale_by_month=not express)``), so the monthly default and
  the annual ``express=True`` hold the same emissions (27 sectors including
  post-meter, 2012-2020); it relies on lair >= v2026.12.6 holding sectors without
  monthly scale factors at their annual rate.

Writing the docs
----------------

Examples run when the docs build, so they show real output, and the build fails when
one breaks.

**A figure in a docstring:** put a ``.. plot::`` directive in the Examples section.
Its code runs (doctest ``>>>`` lines work), and the figure appears under it.

.. code-block:: rst

   Examples
   --------
   .. plot::

      >>> import matplotlib.pyplot as plt
      >>> _ = plt.plot([0, 1, 2], [0, 1, 4])

**Code in an** ``.rst`` **page:** a ``.. ipython:: python`` block runs, and shows each
line with its output, as in an IPython session. Changing a ``.. code-block:: python`` to
``.. ipython:: python`` is enough to make it run. For a figure, put ``@savefig name.png``
on the line above the plotting call.

.. code-block:: rst

   .. ipython:: python

      import matplotlib.pyplot as plt
      import slv

      slv.__version__

      @savefig squares.png width=5in
      plt.plot([0, 1, 2], [0, 1, 4]);

A block that raises or warns fails the build; ``:okexcept:`` or ``:okwarning:`` under
the directive allows one that is meant to. All ``.rst`` pages share one session, so
each page imports and defines what it uses.

**When they run:** ``just build-docs`` runs everything, as CI does; ``just docs-serve``
reruns a page's blocks whenever that page is rebuilt.

**Notebooks, and code cells in Markdown pages,** are off in this project.
``copier update --data docs_notebooks=true`` turns them on; it adds myst-nb, and
Jupyter with it, to the dev tools.

**The API reference** has a page for each class, with tables of its attributes and
methods, and a page for each member; a subclass lists what it defines and links to what
it inherits (``docs/_templates/autosummary/`` and ``docs/_ext/api_pages.py``, from
python-template). The extension also drops from a class docstring the ``Methods``
section and the ``Attributes`` entries that the tables list. A property or attribute's
page is where its See Also and Examples go, as in pandas: give each public one a
docstring that says what it is, and add See Also or Examples where they help. One with
no docstring shows an empty row.

Notes on the tests
------------------

- The pixi env pins the no-MPI ESMF build (``build = "nompi*"``): with the MPICH build,
  the MPI start-up on ``import xesmf`` sometimes killed the whole pytest process (exit
  143, no traceback), in about half the runs.
- ``test_the_numbers_stay_the_same`` (``tests/inversion/test_run.py``) solves the made-up
  inversion of ``tests/inversion/conftest.py`` in a few configs and compares the posterior
  estimate, its std and the reduced chi-square with ``tests/inversion/run_regression.json``.
  A change meant to move them rewrites the file with
  ``SLV_UPDATE_REGRESSION=1 pytest tests/inversion/test_run.py -k numbers``; its diff
  shows what moved.
