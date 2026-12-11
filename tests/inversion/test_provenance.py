"""Tests for slv.inversion.provenance and where run and the sweep put it."""

from __future__ import annotations

import json

import pandas as pd

from slv.inversion import cache, provenance
from slv.inversion.config import InversionConfig
from slv.inversion.sweep import config_id

VERSIONS = ("slv", "fips", "pystilt", "lair", "uataq")
IMPORTS = ("slv", "fips", "stilt", "lair", "uataq")


class TestPackageVersions:
    def test_the_five_packages_in_order(self):
        assert tuple(provenance.package_versions()) == VERSIONS

    def test_versions_are_the_code_that_runs(self):
        # slv is an editable checkout in the test env: git describe, not the last install
        expected = {
            p: cache._pkg_rev(i, p) for p, i in zip(VERSIONS, IMPORTS, strict=True)
        }
        assert provenance.package_versions() == expected

    def test_a_missing_package_reads_unknown(self, monkeypatch):
        def fake(name):
            if name == "uataq":
                raise cache.PackageNotFoundError(name)
            return "1.0"

        monkeypatch.setattr(cache, "_source_dir", lambda import_name: None)
        monkeypatch.setattr(cache, "_dist_version", fake)
        found = provenance.package_versions()
        assert found["uataq"] == "unknown" and found["slv"] == "v1.0"

    def test_columns_are_named_for_the_package(self):
        cols = provenance.version_columns()
        assert tuple(cols) == provenance.VERSION_COLUMNS
        assert cols["pystilt_version"] == cache._pkg_rev("stilt", "pystilt")


class TestRecord:
    def test_holds_the_versions_and_the_config_as_strings(self):
        rec = provenance.record(InversionConfig())
        assert set(rec) == {*provenance.VERSION_COLUMNS, "config"}
        assert all(isinstance(v, str) for v in rec.values())

    def test_config_has_every_field(self):
        config = InversionConfig(prior_base_std=0.02, sites=["wbb", "trx01"])
        fields = json.loads(provenance.record(config)["config"])
        assert fields["prior_base_std"] == 0.02
        assert fields["sites"] == ["wbb", "trx01"]
        assert "cache" in fields and "stilt_project" in fields

    def test_config_rebuilds_the_config(self):
        days = pd.date_range("2016-01-01", "2016-01-31", freq="D")
        config = InversionConfig(
            tstart="2016-01-01",
            tend="2016-02-01",
            flux_freq="MS",
            bias_freq="D",
            bias_std=pd.Series(0.01, index=days),
            mdm_config={"transport": {"fraction": 0.6}},
            background_kwargs={"a": 1},
        )
        text = provenance.record(config)["config"]
        rebuilt = InversionConfig(**json.loads(text))
        assert provenance.config_json(rebuilt) == text
        assert config_id(rebuilt) == config_id(config)
