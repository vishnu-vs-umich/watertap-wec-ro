import pytest

from watertap_contrib.wec_ro.simulation.site_ro_candidate import (
    FORMAT, OUTPUTS, SiteROCandidate,
)


def payload():
    return {
        "format": FORMAT,
        "membrane_area_m2": 700,
        "salinity_g_l": [25, 41],
        "temperature_c": [7, 22],
        "power_kw": [96, 128],
        "values": {
            name: [[[0.5 if name == "recovery" else 1 + i + 2 * j + 4 * k
                     for k in range(2)] for j in range(2)] for i in range(2)]
            for name in OUTPUTS
        },
        "validation": {"passed": True, "holdout_count": 32, "max_quality_error_mg_l": 10},
    }


@pytest.mark.unit
def test_site_candidate_interpolates_and_rejects_extrapolation():
    candidate = SiteROCandidate.from_payload(payload())
    assert candidate.evaluate(33, 14.5, 112, 700)["product_nacl_mg_l"] == pytest.approx(4.5)
    with pytest.raises(ValueError, match="outside"):
        candidate.evaluate(42, 14.5, 112, 700)
    with pytest.raises(ValueError, match="outside"):
        candidate.evaluate(33, 14.5, 95, 700)


@pytest.mark.unit
def test_site_candidate_rejects_failed_quality_gate():
    data = payload()
    data["validation"]["max_quality_error_mg_l"] = 20.1
    with pytest.raises(ValueError, match="quality gate"):
        SiteROCandidate.from_payload(data)
