"""Pruebas unitarias para rechazo de artefactos R-R y filtro Bayesiano HMM."""

import numpy as np
from src.biometrics import (
    BioSensorConfig,
    BiometricHMMFilter,
    RRFeatureExtractor,
    run_biometric_benchmark,
)


def test_hmm_posterior_is_valid_probability_distribution():
    hmm = BiometricHMMFilter()
    for obs in [(68.0, 72.0, 0.05), (95.0, 50.0, 0.85), (140.0, 15.0, 0.12)]:
        post = hmm.update(*obs)
        assert post.shape == (4,)
        assert np.all(np.isfinite(post))
        assert np.all(post >= 0.0)
        assert np.isclose(float(np.sum(post)), 1.0, atol=1e-6)


def test_artifact_rejection_protects_rmssd():
    ext = RRFeatureExtractor(BioSensorConfig())
    # Secuencia limpia alrededor de 800 ms (RMSSD real ~ 36 ms) con 3 artefactos severos
    clean = [818.0, 782.0] * 8
    polluted = clean[:10] + [310.0, 818.0, 782.0, 1580.0, 818.0, 782.0, 500.0, 818.0, 782.0]

    for rr in polluted:
        ext.push_rr(rr)

    raw_rmssd = float(np.sqrt(np.mean(np.diff(polluted) ** 2)))
    _, clean_rmssd, _ = ext.get_features()

    assert raw_rmssd > 180.0
    assert 20.0 < clean_rmssd < 55.0
    assert ext.n_rejected >= 3


def test_hmm_outperforms_raw_heuristic_and_eliminates_chattering():
    stats = run_biometric_benchmark(duration=60.0, seed=42, export_png=False)
    assert stats["acc_hmm"] > 0.85
    assert stats["acc_hmm"] > stats["acc_raw"]
    assert stats["switches_hmm"] < stats["switches_raw"]
    assert stats["switches_hmm"] <= 8
    assert stats["false_combat_hmm"] == 0