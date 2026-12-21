"""
Background module for the SLV
"""

import datetime as dt
from functools import cached_property
from pathlib import Path

import pandas as pd
from lair import noaa
from lair.background import thoning

from slv import get_data_dir


def user_gml_dir() -> Path:
    """``$SLV_USER_DATA_DIR/gml``: where slv keeps the NOAA GML files it downloads."""
    return get_data_dir("SLV_USER_DATA_DIR") / "gml"


def lair_gml_dir() -> Path | None:
    """
    The directory of lair's NOAA GML data (the shared group copy), named by
    ``lair.noaa.GML_DIR_ENV`` (``$LAIR_GML_DIR``); None if unset.
    """
    try:
        return get_data_dir(noaa.GML_DIR_ENV)
    except ValueError:
        return None


class GMLDiscrete(noaa.GMLData):
    """
    NOAA GML discrete sample data with QC filtering and Thoning curve support.

    The file is read from :func:`user_gml_dir` if it is there, else from lair's group copy
    (:func:`lair_gml_dir`); if neither has it (or ``refresh``) it is downloaded over FTP
    into :func:`user_gml_dir`, never into the shared group directory. Where the FTP server
    cannot be reached, fetch a new file once on a machine that can reach it
    (``GMLDiscrete("ch4", "mbo", sample_type="pfp", refresh=True)``) and copy it into
    :func:`user_gml_dir`. ``gml_dir`` pins one directory instead.

    Parameters
    ----------
    specie : str
        The species, such as ``"ch4"``.
    site : str
        The NOAA GML site code, such as ``"mbo"``.
    value_col : str
        The column of the GML file used as the value.
    include_preliminary : bool
        Keep the data flagged preliminary.
    gml_dir : str or pathlib.Path, optional
        Read the file from this directory instead of looking for it.
    refresh : bool
        Download the file again.
    **kwargs
        Passed to ``lair.noaa.GMLData`` (for example ``sample_type``).
    """

    def __init__(
        self,
        specie: str,
        site: str,
        value_col: str = "value",
        include_preliminary: bool = True,
        gml_dir: str | Path | None = None,
        refresh: bool = False,
        **kwargs,
    ):
        if gml_dir is None:
            gml_dir = self._find(specie, site, refresh, **kwargs)
        super().__init__(specie=specie, site=site, gml_dir=gml_dir, **kwargs)

        if refresh or not self.filepath.exists():
            self.directory.mkdir(parents=True, exist_ok=True)
            try:
                self.download()
            except Exception as e:  # ftplib / socket errors
                raise RuntimeError(
                    f"Could not download {self.filename} from NOAA GML ({e}). Fetch it "
                    "once on a machine that can reach NOAA's FTP server, with "
                    f"GMLDiscrete({specie!r}, {site!r}, ..., refresh=True), and copy it "
                    f"into {self.directory}."
                ) from e

        # Drop bad data
        flags = "..P" if include_preliminary else None
        raw = noaa.GMLData.apply_qaqc(self.data, flags=flags)
        assert isinstance(raw, pd.DataFrame)  # a GML text file is read as a frame
        self._raw = raw

        # Extract value column
        # lair types `data` as a frame; here it is the one column, a Series.
        # pyrefly: ignore[bad-assignment]
        self.data = raw.rename(columns={value_col: specie.upper()})[specie.upper()]

    @staticmethod
    def _find(specie, site, refresh, **kwargs) -> Path:
        """
        The directory to read from: the user cache, else the group copy, else the user
        cache (to download into).
        """
        try:
            user = user_gml_dir()
        except ValueError:
            user = None
        dirs = [d for d in (user, lair_gml_dir()) if d is not None]
        if not refresh:
            for d in dirs:
                probe = noaa.GMLData(specie=specie, site=site, gml_dir=d, **kwargs)
                if probe.filepath.exists():
                    return d
        if user is None:
            raise ValueError(
                f"No NOAA GML file for {specie} at {site} in {lair_gml_dir()}; set "
                "SLV_USER_DATA_DIR so it can be downloaded there."
            )
        return user

    @cached_property
    def latitude(self) -> float:
        """Latitude of the sampling site."""
        return self._raw.latitude.values[0]

    @cached_property
    def longitude(self) -> float:
        """Longitude of the sampling site."""
        return self._raw.longitude.values[0]

    def thoning_curve(
        self, smooth_time: list[dt.datetime] | None = None, **kwargs
    ) -> pd.Series:
        """
        Thoning curve fit to the discrete sample data.

        Parameters
        ----------
        smooth_time : list[dt.datetime] | None
            Times to evaluate the smooth curve at. If None, use the data times.
        **kwargs : dict
            Additional arguments to pass to the Thoning filter.

        Returns
        -------
        pd.Series
            Smoothed curve.
        """
        data = self.data
        assert isinstance(data, pd.Series)  # the value column (see `__init__`)
        return thoning(data, smooth_time=smooth_time, **kwargs)
