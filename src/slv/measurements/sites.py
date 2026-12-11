"""The packaged SLV site config (``site_config.csv``) and coordinate lookup."""

from importlib.resources import files

import pandas as pd


def load_site_config() -> pd.DataFrame:
    """Loads the internal site_config.csv into a Pandas DataFrame."""
    # Locate the file dynamically within the installed package
    csv_path = files("slv.measurements").joinpath("site_config.csv")

    # Read the file using standard Pandas
    with csv_path.open("r") as f:
        site_df = pd.read_csv(f, index_col="stid")

    return site_df


def get_site_coordinates(site_id: str) -> tuple[float, float]:
    """
    ``(longitude, latitude)`` of ``site_id`` from ``site_config.csv``.

    Longitude first, as everywhere else in slv.

    Parameters
    ----------
    site_id : str
        A site of ``site_config.csv``.

    Returns
    -------
    (float, float)
        Longitude and latitude in degrees.
    """
    df = load_site_config()

    if site_id not in df.index:
        raise ValueError(f"Site {site_id} not found in site_config.csv")

    lon, lat = df[["longitude", "latitude"]].loc[site_id].to_numpy(dtype=float)
    return float(lon), float(lat)
