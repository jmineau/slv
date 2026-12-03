Quickstart
==========

Two things that run with nothing but the package installed: a map of the valley
with some measurement sites on it, and an hourly mean of a CH4 record. The record
here is made up; the :doc:`measurements guide <guides/measurements>` loads the real
one.

A map of the valley
-------------------

:class:`~slv.basemap.SaltLake` makes a cartopy map of the valley; each ``add_*``
method adds a layer and returns the map, so calls chain. ``tiles=None`` draws no tiles
(no network); ``tiles="terrain"`` draws Stadia's terrain tiles and needs
``$STADIA_API_KEY``.

.. ipython:: python

   import matplotlib.pyplot as plt
   from slv.basemap import SaltLake

   m = SaltLake(tiles=None).add_sites(["wbb", "ldf", "hdp"], labels={"wbb": "UOU"})
   m.add_legend().add_north_arrow();

   @savefig quickstart_map.png width=4in
   m.fig;

Hourly CH4 at one site
----------------------

:func:`~slv.measurements.aggregate_obs` bins a table of observations in time. It
wants the columns :func:`~slv.measurements.load_concentrations` returns: ``Time_UTC``,
``site``, ``instrument`` and the pollutant.

.. ipython:: python

   import numpy as np
   import pandas as pd
   from slv.measurements import aggregate_obs

   times = pd.date_range("2024-01-01", periods=180, freq="1min")
   obs = pd.DataFrame(
       {
           "Time_UTC": times,
           "site": "wbb",
           "instrument": "lgr_ugga",
           "CH4": 2.0 + 0.01 * np.sin(np.arange(180) / 20),  # ppm
       }
   )
   aggregate_obs(obs, freq="1h")

Where next
----------

* The data behind real runs is found through environment variables:
  :doc:`installation`.
* Reading towers and the TRAX trains, background and PCAP filtering:
  :doc:`guides/measurements` and :doc:`guides/trax`.
* A flux inversion, its bias offsets and sweeps over its settings:
  :doc:`guides/inversion`, :doc:`guides/bias-and-provenance` and :doc:`guides/sweeps`.
