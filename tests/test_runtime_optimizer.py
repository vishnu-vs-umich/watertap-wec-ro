from pathlib import Path

import numpy as np

from watertap_contrib.wec_ro.ro_models.surrogate.ro.run_watertap_ro import (
    run_watertap_ro_single,
)
from watertap_contrib.wec_ro.simulation.run_simulation import run
from watertap_contrib.wec_ro.simulation.surrogate_artifacts import SurrogateArtifacts
from watertap_contrib.wec_ro.simulation.train_surrogates import train_surrogates
from watertap_contrib.wec_ro.wave_models.surrogate.wave.run_wec_wave import run_wave_single


def _artifacts(tmp_path: Path) -> SurrogateArtifacts:
    return SurrogateArtifacts(root=tmp_path / "surrogates")


def test_train_artifacts_exist_and_load(tmp_path):
    artifacts = _artifacts(tmp_path)
    train_surrogates(
        artifacts=artifacts,
        wec_backend="synthetic",
        ro_backend="surrogate-formula",
        wave_hs_values=np.array([1.0, 2.0]),
        wave_tp_values=np.array([6.0, 8.0]),
        ro_points=8,
    )
    assert artifacts.wave_data.exists()
    assert artifacts.wave_surrogate.exists()
    assert artifacts.ro_data.exists()
    assert artifacts.ro_surrogate.exists()

    wave = artifacts.eval_wave(2.0, 8.0)
    ro = artifacts.eval_ro(120.0, 700.0)
    assert wave["p_pump_mean_kw"] >= 0.0
    assert ro["permeate_m3_h"] >= 0.0


def test_surrogate_vs_truth_holdout_error(tmp_path):
    artifacts = _artifacts(tmp_path)
    train_surrogates(
        artifacts=artifacts,
        wec_backend="synthetic",
        ro_backend="surrogate-formula",
        wave_hs_values=np.array([0.8, 1.6, 2.4, 3.2]),
        wave_tp_values=np.array([5.5, 7.0, 8.5, 10.0]),
        ro_points=12,
    )

    wave_truth = run_wave_single(2.0, 8.0, backend="synthetic")
    wave_pred = artifacts.eval_wave(2.0, 8.0)
    wave_rel_err = abs(wave_pred["p_pump_mean_kw"] - wave_truth["p_pump_mean_kw"]) / max(
        wave_truth["p_pump_mean_kw"], 1e-6
    )
    assert wave_rel_err < 0.35

    ro_truth = run_watertap_ro_single(150.0, 700.0, backend="analytical")
    ro_pred = artifacts.eval_ro(150.0, 700.0)
    ro_rel_err = abs(ro_pred["permeate_m3_h"] - ro_truth["permeate_m3_h"]) / max(
        ro_truth["permeate_m3_h"], 1e-6
    )
    assert ro_rel_err < 0.35


def test_end_to_end_backend_combinations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    artifacts = SurrogateArtifacts(root=Path("data") / "surrogates")
    train_surrogates(
        artifacts=artifacts,
        wec_backend="synthetic",
        ro_backend="surrogate-formula",
        wave_hs_values=np.array([1.0, 2.0]),
        wave_tp_values=np.array([6.0, 8.0]),
        ro_points=8,
    )

    combos = [
        ("synthetic", "surrogate-formula"),
        ("wave-surrogate", "surrogate-formula"),
        ("synthetic", "ro-surrogate"),
        ("wave-surrogate", "ro-surrogate"),
    ]
    for wec_backend, ro_backend in combos:
        out = run(
            wec_backend=wec_backend,
            ro_backend=ro_backend,
            quick_test=True,
            train_surrogates_flag=False,
            reset_surrogates=False,
        )
        assert out["ranking"].shape[0] > 0
        assert out["best_design_summary"]["lcow_usd_m3"] > 0.0
