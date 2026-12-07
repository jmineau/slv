Bias offsets and what a result records
======================================

Bias offsets
------------

An offset can be solved for with the fluxes: ``bias_std`` adds a bias block to the
state, one offset per interval that has obs. The offset is added to the modeled value
of every obs in its interval (its column in the forward operator is 1), so a positive
offset means the model was low. The interval is the flux interval unless ``bias_freq`` says otherwise, and with the
default ``bias_grouping`` the offset is shared by every site (``"site"`` and
``"site_group"`` give each site or organization its own). ``bias_std`` is one prior std
for every offset, or a Series of std by interval start; the offsets are independent of
one another. One offset a day under monthly fluxes, shared by a tower and a mobile site,
with a prior std that differs by day:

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
periods from ``tstart`` to ``tend``, which must be on its boundaries as for
``flux_freq`` (any day for ``"D"``); ``config.bias_time_bins`` lists them, and each
offset is labeled by its interval's start. The posterior offsets are
``post.estimate.to_series("bias")``.

What a result records
---------------------

``run`` records the versions of slv, fips, pystilt, lair and uataq that solved the
inversion, and the whole config, in ``post.attrs``: a dict of strings, with the keys
``slv_version``, ``fips_version``, ``pystilt_version``, ``lair_version``,
``uataq_version`` and ``config`` (the config as JSON, every field except the map
tiler). The versions are those of the installed packages; for an editable install
(``uv sync``, ``pip install -e``) that is the version at the last install, so reinstall
after a new tag. :func:`slv.inversion.provenance.record` makes the same dict from a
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

With a solved ``post``, ``post.attrs["slv_version"]`` reads one, and the same keys go
into a file as netCDF attributes of the estimate:

.. code-block:: python

   est = post.estimate.to_xarray()  # a DataArray, or a Dataset with several blocks
   est.attrs.update(post.attrs)
   est.to_netcdf("estimate.nc")

``attrs`` is slv's own attribute on the fips ``Posterior`` (fips gives it none), so
pickling a posterior drops it, and so does ``post.with_gamma(...)``: write it out beside
the result, as above, when you save one. A DataArray's attributes are those of its
variable in the file (``xarray.open_dataset("estimate.nc")["flux"].attrs``).

The versions are not part of the cache keys or of a config's id, so recording them
changes neither.
