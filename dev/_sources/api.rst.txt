API reference
=============

The names a workflow uses, by topic. Every class and function has a page of its own;
a class's page lists its attributes and methods, each on a page of its own. The steps
behind these names, the tables and the thresholds are in the modules, listed at the
end.

Domain and maps
---------------

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   slv.domain
   slv.get_data_dir
   slv.basemap.SaltLake
   slv.basemap.cached_tiler
   slv.basemap.stadia_tiles

Measurements
------------

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   slv.measurements.load_concentrations
   slv.measurements.aggregate_obs
   slv.measurements.load_site_config
   slv.measurements.get_site_coordinates
   slv.emissions.load_point_sources

TRAX
----

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   slv.measurements.mobile.obs.build_trax_obs
   slv.measurements.mobile.obs.load_trax_obs
   slv.measurements.mobile.obs.load_trax_fixes
   slv.measurements.mobile.gps.read_trax_gps
   slv.measurements.mobile.gps.merge_with_gps
   slv.measurements.mobile.location.classify_location
   slv.measurements.mobile.receptors.load_trax_network_points
   slv.measurements.mobile.receptors.find_segment_crossings
   slv.measurements.mobile.receptors.build_trax_receptors
   slv.measurements.mobile.receptors.find_dwells
   slv.measurements.mobile.receptors.build_dwell_receptors
   slv.measurements.mobile.receptor_obs.trax_receptor_observations
   slv.measurements.mobile.transects.build_network_transects
   slv.measurements.mobile.transects.build_trax_transects
   slv.measurements.mobile.transects.load_network_transects
   slv.measurements.mobile.transects.load_transects

Meteorology
-----------

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   slv.meteorology.mesowest.station_hourly
   slv.meteorology.mesowest.load_station_metadata
   slv.meteorology.mesowest.nearest_station
   slv.meteorology.mesowest.wind_sector
   slv.meteorology.pcaps.get_pcap_events
   slv.meteorology.pcaps.filter_pcap_events

Inversion
---------

.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   slv.inversion.config.InversionConfig
   slv.inversion.pipelines.build_problem
   slv.inversion.pipelines.run
   slv.inversion.report.summarize
   slv.inversion.report.run_metrics
   slv.inversion.report.fit_metrics
   slv.inversion.report.domain_totals
   slv.inversion.sweep.Sweep
   slv.inversion.sweep.SweepResults
   slv.inversion.sweep.run_sweep_job
   slv.inversion.provenance.record

Modules
-------

Everything the package defines, a page per module.

.. autosummary::
   :toctree: _autosummary
   :recursive:

   slv
