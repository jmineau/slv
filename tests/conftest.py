"""Shared test setup."""

import matplotlib.pyplot as plt
import pytest


@pytest.fixture(autouse=True)
def no_production_stilt_project(tmp_path, monkeypatch):
    """
    Point InversionConfig.stilt_project at an empty directory.

    On CHPC $SLV_STILT_DIR is the production PYSTILT project; a test that reaches the
    Jacobian build without stubbing it would otherwise scan ~117 k real simulations.
    """
    monkeypatch.setenv("SLV_STILT_DIR", str(tmp_path / "no-stilt-project"))


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure a test drew."""
    yield
    plt.close("all")
