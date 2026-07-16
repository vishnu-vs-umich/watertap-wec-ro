import json
from pathlib import Path

import pytest

from watertap_contrib.wec_ro.simulation.train_surrogates import _resolve_wec_scale_factor


def test_resolve_wec_scale_factor_defaults_to_one():
    assert _resolve_wec_scale_factor() == 1.0


def test_resolve_wec_scale_factor_prefers_explicit_value(tmp_path: Path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"selected_scale_factor": 7.0}), encoding="utf-8")
    assert _resolve_wec_scale_factor(wec_scale_factor=3.5, design_summary_path=str(summary)) == 3.5


def test_resolve_wec_scale_factor_reads_design_summary(tmp_path: Path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"selected_scale_factor": 2.75}), encoding="utf-8")
    assert _resolve_wec_scale_factor(design_summary_path=str(summary)) == 2.75


def test_resolve_wec_scale_factor_requires_selected_scale_factor(tmp_path: Path):
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"foo": 1.0}), encoding="utf-8")
    with pytest.raises(KeyError):
        _resolve_wec_scale_factor(design_summary_path=str(summary))
