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
      __init__.py        version metadata + get_data_dir(env_var) helper
      domain.py          SLV inversion domain constants (XMIN/XMAX/YMIN/YMAX,
                         BBOX, EXTENT) and the mobile GPS sanity bounds (GPS_BBOX,
                         ALTITUDE_RANGE_MSL)
      basemap.py         SaltLake — cartopy map of the valley; chainable add_* layers
                         (population, trax, sites, mesowest, points, interstates, borders,
                         inventory, legend, locator_map, north_arrow). Data via load_* functions
                         ($SLV_SPATIAL_DIR group data; $SLV_USER_DATA_DIR census ACS 2022 +
                         mesowest/); tiles="terrain" = Stadia stamen_terrain ($STADIA_API_KEY,
                         network when drawn; attribution added). cached_tiler builds any
                         cartopy tiler with a disk cache (see its docstring). Tests:
                         tests/test_basemap.py, synthetic data, no network.
                         (tiler, inventory, borders, TRAX, sites, ...)
      measurements/
        __init__.py      re-exports aggregate_obs, load_concentrations,
                         get_site_coordinates, load_site_config
        aggregate.py     observation aggregation helpers
        background.py    background concentration logic
        concentrations.py  load measurement concentrations
        instruments.py   site/instrument metadata
        mobile/          TRAX / mobile platform subpackage (one concern per module; the
                         package __init__ re-exports only the workflow (its __all__), so
                         the steps, tables and thresholds are imported from their modules)
          network.py     TRAX lines/points, storage yards (JRRSC and MRSC both
                         packaged), shed footprints, filter_near_routes (dissolved
                         buffers - no duplicates on shared track), get_geodf, UTM12;
                         group_dir() and the GROUP_DIR / USER_DIR attributes resolve the data
                         roots on use (module __getattr__) -- keep slv importable without
                         the CHPC env vars, CI relies on it
          gps.py         thin uataq wrappers: read_lin_gps (lin gps qaqc; uataq names
                         the sat count N_Satellites -> renamed N_Sat), read_horel_cr1000
                         (horel gps+cr1000 at lvl="raw" = the h5 files; the horel
                         qaqc/final CSVs lack NSAT/RSTS), read_trax_gps (by era: lin
                         before 2018-11-19, horel after, fill_gaps=True fills horel
                         outages from the lin GPS), merge_with_gps (horel_fallback:
                         rows the lin GPS never covered are georeferenced from the horel
                         logger where the Pi clock checks out -- lin_clock_offset_by_day /
                         clock_checked_days / fill_gps_gaps_with_horel; a row whose lin fix
                         the altitude/route/yard filters dropped is no gap, and the horel
                         positions pass the same filters; gps_source tags each row);
                         read_lin_gps, read_horel_cr1000 and read_trax_gps take num_processes
                         (the files are read on that many processes; build_trax_obs passes its
                         own to the location step's GPS read); sort_by_time (time, then
                         latitude, longitude, CH4: two readings can share a GPS second, and
                         merge_with_gps, load_trax_fixes, find_segment_crossings,
                         build_network_transects and trax_receptor_observations all sort with it,
                         so their results do not depend on the order of tied rows)
          location.py    per-minute indoor/outdoor classifier: depot (degraded GPS:
                         scatter > 1 m, 15-min vote; or a standing minute
                         thrown 30-300 m out of a yard with scatter > 1 m) / yard / line
                         (pass-by within 300 m of a yard) / route / stopped / unknown
                         (no fix, > 100 m off track, clean-fix ejecta); moving needs the
                         minute medians to move (speed_est >= 1.5 m/s), not just a speed:
                         shed multipath fakes 2-15 m/s; state_intervals, label_observations;
                         location_features(num_processes=) measures every fix's distance to the
                         track and the yards on that many threads (shapely releases the GIL;
                         build_trax_obs passes its own num_processes); LOCATION_SETS,
                         filter_location, label_trax_location (state/indoor/yard_name on an
                         obs frame)
          calibration.py cal_source tags + trax_uncalibrated_windows.csv handling;
                         trax_epoch_offsets.csv (manual-cal era analyzer offsets vs UOU,
                         -0.002..-0.024 ppm): epoch_offset_column stores them per row,
                         apply_epoch_offset subtracts them and records them in
                         epoch_offset_applied_ppm, zeroing epoch_offset_ppm, so a second
                         application does nothing (load_trax_obs(epoch_offset=False) to
                         test without, no rebuild needed)
          obs.py         build_trax_obs (per-year chunks; slope guard on calibrated rows; every GPS fix + cal_source + low_pressure + state/indoor/
                         yard_name) / load_trax_obs(location="on_track"|"outdoor"|"all")
                         cached at $SLV_USER_DATA_DIR/trax/obs.parquet; load_trax_fixes (the GPS
                         columns of obs.parquet only).
                         load_trax_obs filters on the rows first (cal_source, low_pressure,
                         location), then applies the epoch offset and builds the points for the
                         rows kept only: the whole record is 105 M rows, about half on track.
                         The build settings (slope_tol, low_pressure, ...) apply only when the
                         cache is built: with the cache present, load_trax_obs raises if given
                         one without rebuild=True (the file does not record its settings).
          qc.py          the QC rules build_trax_obs applies and their thresholds: the
                         2026-09-22 audit rules, all from obs._read_support (qaqc CH4/flag/
                         cavity P read WITHOUT normalize_pollutant): apply_pressure_rule
                         (flag -64 overwrites -63 in lgr_ugga_qaqc.r, so pressure is
                         re-checked here; manual_cal rows exempt -- apply_low_pressure_rule
                         owns them and sets the low_pressure tag from the measured pressure,
                         never from flag -63 alone, for the same reason), apply_dropout_rule + dropout_times (+-8 min around any
                         atmosphere row < 1.70 ppm: a laser dropout reads low for minutes to
                         hours and its shoulder passes QC), recover_hot_rows (flag -64 rows
                         have a fitted CH4d_m but a blanked CH4d_ppm_cal: qaqc value / slope,
                         atmosphere rows only, through normalize_pollutant's ID check; filled
                         in before apply_slope_guard, which then judges them too; the guard compares
                         each slope with the day's median, or with 1 where that median is itself
                         more than slope_tol from 1)
          transects.py   transect matrices obs[transect, point]: build_network_transects
                         (one matrix over the 50-m network points for all lines: per-epoch
                         inlet lag -> snap 60 m -> line by windowed vote among the point's
                         own letters (assign_lines) -> transits per line via
                         lair.transects.split_transits -> cell means with terminus dwells
                         trimmed), build_trax_transects (one NetCDF per year under
                         $SLV_USER_DATA_DIR/trax/transects/network/), load_network_transects;
                         load_transects reads the archived per-line matrices (to 2023-04,
                         provenance only). load_trax_obs(time_range=) reads one year of
                         obs.parquet via a row-group filter; apply_epoch_offset computes the
                         offset column when a parquet predates it
          receptors.py   STILT receptors for paper 2: load_trax_network_points (the 50-m
                         points from load_trax_points(50) — same points_along_line generator
                         as the 2-km points, so shared track is one row of points — each
                         tagged with its nearest 2-km segment; cached points_50m_network.geojson),
                         find_segment_crossings
                         (runs of fixes on one segment, gap <= 10 min; `lines` = letters common
                         to the points hit), release_points (segment points on the crossing's
                         line — a junction segment holds several lines' arms), build_trax_receptors
                         (one PYSTILT MultiPointReceptor per crossing at the median time;
                         coverage measured along the route via s_<line>, duration filter),
                         find_dwells / build_dwell_receptors (parked-train point receptors,
                         r_idx dwell_<d>_<YYYYMMDDHH>, freq >= 1h) / label_dwell_site (yard),
                         filter_receptor_hours (fixed UTC_OFFSET, standard-time hours).
                         Driver: SLV/stilt/ops/build_trax_receptors.py
          receptor_obs.py the CH4 observation for each TRAX receptor: trax_receptor_observations
                         (mean CH4 over a crossing's pass / a dwell's hour, window shifted by the
                         per-epoch inlet lag, keyed (obs_location, obs_time) via
                         stilt.read_receptors so it matches the footprints exactly),
                         inlet_lag_seconds. Driver: SLV/stilt/ops/build_trax_receptor_obs.py.
                         Consumed by InversionConfig.mobile_obs -> get_slv_observations
                         (load_mobile_obs); cache keys on mobile_obs_key (path+size+mtime).
          wyoming.py     Wyoming mobile lab (Aeris + met readers, ratios, wind-barb map)
          jrrsc.geojson, mrsc.geojson (yards), trax_depots.geojson (sheds),
          trax_uncalibrated_windows.csv  packaged data; the yard polygons ship with
                         the package so nothing but UTA_TRAX.geojson comes from group data
        pollutants.py    pollutant metadata
        sites.py         site_config loader (load_site_config); get_site_coordinates resolver
        site_config.csv  packaged data
      emissions/
        __init__.py      re-exports load_point_sources
        point_sources.py  the CH4 point sources and their map markers (SaltLake.add_point_sources draws them)
        ch4_point_sources.csv  packaged data
      meteorology/
        __init__.py      no imports: import the submodules explicitly
                         (`from slv.meteorology import pcaps`)
        mesowest.py      MesoWest surface observations for the SLV sites (hourly station
                         archives under $SLV_USER_DATA_DIR/mesowest)
        pcaps.py         SLV-specific PCAP wrappers
      inversion/         the inversion package, below
      py.typed           ships type hints
    tests/               pytest
    docs/                Sphinx
    pixi.lock            the environment with xesmf, locked ([tool.pixi] in pyproject.toml)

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
      __init__.py      re-exports InversionConfig, build_problem, run, Sweep,
                       run_sweep_job, SweepResults
      config.py        InversionConfig — pydantic-ish config for an inversion;
                       stilt_project_dir() ($SLV_STILT_DIR);
                       state_grid (stilt Grid, domain snapped outward to whole cells) is
                       the one definition of the flux cells, `grid` takes its axes
      pipelines.py     the pipeline proper, as functions of the config: get_obs / get_prior /
                       get_constant (pandas Series) / get_flux_jacobian (a fips Operator,
                       receptor rows) / get_prior_error (cached components),
                       filter_state_space (the time range), get_bias (fips.offset_block),
                       obs_sites, build_location_site_map (STILT location ids to sites);
                       build_problem(config) -> fips.Problem (labels rounded to
                       LABEL_DECIMALS, the Jacobian placed on the obs, daily means by
                       fips.aggregate.mean); run(config, problem=None) -> fips.Posterior
      cache.py         component cache: DEFAULT_COMPONENT_DEPS sets, _component_hash,
                       _pkg_rev / _version_tag, fips_cache (pickles what the function returns),
                       file_key (an input file's path + size + mtime)
      _once.py         one_run / once: what two steps of one build_problem both need is made once
      mdm.py           DEFAULT_MDM_CONFIG, get_mdm_comp_configs (mdm_config merged into the
                       defaults), mdm_components, get_modeldata_mismatch (cached; their sum
                       on the obs), multiplicative_scale, per_obs_std (subhour)
      coverage.py      check_state_cells, covered_state (the Jacobian coverage filter's
                       cells; the problem of them is problem.restrict(keep))
      report.py        domain totals (calculate_total_flux, fluxes_as_inventory), fit_metrics
                       (RMSE, bias, R^2: the one source for summarize and the sweep table),
                       summarize (prints), desroziers_diagnostic, plot_inputs/results/diagnostics
      priors.py        prior flux construction
      covariances.py   covariance models: build_prior_error (Kronecker factors),
                       build_mdm_error (one MDM component)
      data.py          inversion-time data loading
      background.py    inversion background model
      viz.py           inversion-specific plotting; plot_flux_maps (the
                       prior/posterior/difference maps), plot_flux_with_coverage (one
                       field, the cells outside the state shaded), plot_obs (obs, prior and
                       posterior over time, one figure per location or site)
      sweep.py         Sweep / run_sweep_job / SweepResults — hyperparam sweeps
      provenance.py    package_versions / record: the versions and config that run
                       stores as post.attrs and the sweep writes as <package>_version columns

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
(``COMPONENT_PACKAGES``, ``_release``: an editable checkout's static pyproject version
or latest git tag, else the installed version). A release, not an edit, rebuilds the
obs, prior, MDM and constant.

Input files are keyed by what is in them, never by path alone: ``mobile_obs_key`` and
``background_kwargs_key`` (the CT-STILT ``csv_path``) are path + size + mtime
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
  site must resolve through ``pipelines.obs_sites`` (receptor -> the single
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
- ``sweep.config_id`` leaves out a field in ``_LATER_FIELD_DEFAULTS`` while it is at its
  default (``bias_freq``), so a config that does not use a field added later keeps the
  id it had; add a new scientific field there with its default.
- ``InversionConfig.mdm_config`` keys must be names in ``DEFAULT_MDM_CONFIG`` (part,
  instr, aggr, subhour, bg, transport); ``get_mdm_comp_configs`` raises on anything
  else. Retired keys (``transport_pbl``, ``transport_wind``) used to be ignored
  silently, leaving the MDM cache hash unchanged. A component's parameters are checked
  too: a misspelled one (``fracton``) raises instead of running the default.
- ``get_slv_observations`` loads the TRAX route points only when a mobile site is in
  ``sites``; tower-only runs need no TRAX data.
- ``build_problem`` runs inside ``_once.one_run``, and ``once(key, make)`` makes what two
  steps both need once: the tower CH4 record the obs and the within-hour std read
  (``data._load_tower_ch4``) and the PYSTILT project selection the footprint keys and the
  Jacobian read (``pipelines._select_simulations``, ``_project_footprints``). Outside a run
  every call makes its own, so the ``get_*`` functions still work on their own. A new
  shared step needs a key that names every argument its result depends on.
- ``InversionConfig.stilt_project`` defaults to ``SLV_STILT_DIR`` if set and not empty, else
  ``None``: the config still builds (docs examples, tests), and opening the projects
  (``stilt_projects``, the Jacobian build) raises ``ValueError`` naming the variable.
- ``load_epa_prior`` reads EPA's express product either way
  (``EPAv2(express=True, scale_by_month=not express)``), so the monthly default and
  paper 1's annual ``express=True`` hold the same emissions (27 sectors including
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
  143, no traceback), about half the runs until 2026-10-05.
