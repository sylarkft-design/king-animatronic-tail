"""Pruebas unitarias y de validación en MuJoCo para Admitancia Virtual por IMU."""

import numpy as np
from src.config import TailConfig
from src.admittance import IMUConfig, NoisyIMUSensor, VirtualAdmittanceTail, run_admittance_benchmark


def test_mass_matrix_is_symmetric_positive_definite():
    adm = VirtualAdmittanceTail(TailConfig())
    assert np.allclose(adm.M, adm.M.T)
    eigvals = np.linalg.eigvalsh(adm.M)
    assert np.all(eigvals > 0.0)


def test_inertial_sway_direction_on_pelvis_turn():
    adm = VirtualAdmittanceTail(TailConfig())
    # Aceleración lateral positiva (+Y) debe hacer que la cola quede rezagada hacia -Y (phi1 < 0)
    for _ in range(40):
        _, ang = adm.step(np.array([0.0, 3.0, 0.0, 0.0]), dt=0.004)
    assert ang[2] < -0.05  # phi1 negativo


def test_noise_rejection_at_rest():
    adm = VirtualAdmittanceTail(TailConfig())
    imu = NoisyIMUSensor(IMUConfig(), seed=7)
    yaws = []
    for _ in range(500):  # 2 segundos quieto solo con ruido MEMS
        meas = imu.read(0.0, 0.0, 0.0, 0.0)
        _, ang = adm.step(meas, dt=0.004)
        yaws.append(ang[2])
    # El balanceo espurio por ruido de IMU debe ser imperceptible (< 2 grados)
    assert float(np.std(yaws)) < np.deg2rad(2.0)


def test_admittance_tracks_passive_physics_better_than_locked_servo():
    cfg = TailConfig()
    stats = run_admittance_benchmark(cfg, duration=10.0, export_png=False)
    assert stats["corr_adm"] > 0.70
    assert stats["rmse_adm_cm"] < 0.75 * stats["rmse_lock_cm"]
    assert stats["peak_tau_adm"] < cfg.servo_stall_torque_nm / 2.0