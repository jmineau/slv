"""The helpers other inversion modules import are public names in the module that owns them."""

from slv.inversion import pipelines, provenance, report


def test_helpers_shared_across_modules_have_public_names():
    assert callable(provenance.to_json)
    assert callable(report.domain_totals)
    assert callable(pipelines.rounded)
