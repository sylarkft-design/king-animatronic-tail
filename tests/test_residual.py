"""Pruebas unitarias y de ablación Sim-to-Real para Dinámica Residual (v2.0)."""

import time
import numpy as np
from src.config import TailConfig
from src.residual import HybridResidualModel, RealPlantConfig, run_residual_ablation


def test_residual_model_esp32_footprint_and_latency():
    cfg = TailConfig()
    rng = np.random.default_rng(0)
    q = rng.uniform(-0.4, 0.4, size=(400, 4))
    dq = rng.uniform(-1.0, 1.0, size=(400, 4))
    ddq = rng.uniform(-2.0, 2.0, size=(400, 4))
    u = rng.uniform(-0.02, 0.02, size=(400, 4))

    model = HybridResidualModel(cfg)
    model.fit(q, dq, ddq, u)

    # Cabe sobrado en la SRAM de un ESP32-S3 (< 1000 parámetros float32)
    assert model.n_params < 1000

    # Latencia de inferencia por paso < 1 ms en CPU (sobrado para lazo de 250 Hz = 4 ms)
    t0 = time.perf_counter()
    for _ in range(200):
        pred = model.predict(q[0], dq[0], ddq[0])
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    assert pred.shape == (4,)
    assert np.all(np.isfinite(pred))
    assert avg_ms < 1.0


def test_sim_to_real_ablation_hybrid_beats_nominal_and_pure_ml():
    cfg = TailConfig()
    s = run_residual_ablation(cfg, RealPlantConfig(), export_png=False)

    # 1. La perturbación (pelaje + espuma + fricción) sí genera una brecha Sim-to-Real real
    assert s["nom_real_all"] > 1.4 * s["nom_clean_rmse"]

    # 2. El modelo Híbrido recorta el error en más de la mitad frente al Nominal
    assert s["hyb_real_all"] < 0.45 * s["nom_real_all"]

    # 3. En extrapolación OOD (Combate alto + Latigazo), el Híbrido supera a ML Puro Caja Negra
    assert s["hyb_real_ood"] < s["ml_real_ood"]

    # 4. Restricciones físicas respetadas (pull-only y torque bajo el límite del STS3215)
    assert s["hyb_min_tension"] >= -1e-6
    assert s["hyb_peak_tau"] < cfg.servo_stall_torque_nm