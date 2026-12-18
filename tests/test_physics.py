"""Pruebas unitarias de estabilidad física, bioseñales y límites de actuadores."""

import numpy as np
from src.config import TailConfig
from src.cpg import HybridTailController, compute_biometric_state
from src.simulate import run_headless


def test_anti_buckling_criterion():
    cfg = TailConfig()
    assert cfg.anti_buckling_margin(axial_load_prox_N=55.0) > 1.2


def test_biometric_imu_prevents_false_combat_while_walking():
    # Pulso elevado por caminar (IMU alta) NO debe disparar Combate ni Acecho
    arousal_walk, w_walk = compute_biometric_state(bpm=92.0, rmssd=56.0, imu_act=0.85)
    assert arousal_walk < 0.25
    assert int(np.argmax(w_walk)) == 1  # Estado dominante: Caminata

    # Pulso alto + HRV bajo con cuerpo casi quieto SÍ debe disparar Combate
    arousal_combat, w_combat = compute_biometric_state(bpm=136.0, rmssd=18.0, imu_act=0.10)
    assert arousal_combat > 0.85
    assert int(np.argmax(w_combat)) == 3  # Estado dominante: Combate King


def test_cpg_rk4_stability_and_bounds():
    cfg = TailConfig()
    ctrl = HybridTailController(cfg)
    for k in range(2000):
        out = ctrl.step((k * 0.01) % 20.0, 0.01)
        assert np.all(np.isfinite(out.dl_ref))
        assert 0.0 <= out.lam <= 1.0
        assert np.max(np.abs(out.dl_ref)) < 0.06  # Recorrido físico acotado (< 60 mm)


def test_mujoco_full_scenario_physical_limits():
    cfg = TailConfig()
    log = run_headless(cfg, duration=20.0, log_stride=10)
    mask = log["t"] >= 0.5

    # 1. Tendones estrictamente pull-only (jamás empujan)
    assert np.all(log["tensions"] >= -1e-6)

    # 2. La cola nunca choca ni arrastra por el suelo estando erguido
    assert float(np.min(log["tip_z"][mask])) > 0.08

    # 3. Torque dentro de la capacidad del Feetech STS3215 con margen >= 2x en pico
    peak_tau_prox = float(np.max(log["torques"][mask, :2]))
    rms_tau_prox = float(np.sqrt(np.mean(log["torques"][mask, :2] ** 2)))
    assert peak_tau_prox < cfg.servo_stall_torque_nm / 2.0
    assert rms_tau_prox < cfg.servo_cont_torque_nm