"""Control de Admitancia Virtual por IMU (250 Hz) para servos no reversibles (STS3215).

Usa un modelo lagrangiano reducido exacto (proyección de las 24 vértebras de TailConfig
a las 2 coordenadas de curvatura constante) con calibración de fase, amortiguamiento
y compensación de compliancia frente a la dinámica física de MuJoCo.
"""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from src.config import TailConfig
from src.cpg import scenario_inputs
from src.simulate import _setup_model, _apply_control_step


@dataclass(frozen=True)
class IMUConfig:
    """Parámetros de ruido y muestreo representativos de una ICM-42688-P a 250 Hz."""
    sample_dt: float = 0.004       # 250 Hz (cada 2 pasos de MuJoCo dt=0.002)
    accel_noise_std: float = 0.08  # Ruido blanco acelerómetro [m/s^2]
    gyro_noise_std: float = 0.004  # Ruido blanco giroscopio [rad/s]
    accel_bias: float = 0.02       # Sesgo residual de calibración [m/s^2]
    gyro_bias: float = 0.001       # Deriva residual de giroscopio [rad/s]
    lp_accel_hz: float = 24.0      # Filtro pasa-bajos rápido (menor desfase) [Hz]
    lp_gyro_hz: float = 20.0       # Filtro pasa-bajos rápido giroscopio [Hz]


class NoisyIMUSensor:
    """Simula lecturas crudas de acelerómetro y giroscopio en el marco local de la pelvis."""

    def __init__(self, imu_cfg: IMUConfig = IMUConfig(), seed: int = 42):
        self.cfg = imu_cfg
        self.rng = np.random.default_rng(seed)

    def read(self, ax_true: float, ay_true: float, az_true: float, wz_true: float) -> np.ndarray:
        """Retorna [ax, ay, az, wz] contaminados con ruido gaussiano y sesgo."""
        n_a = self.rng.normal(0.0, self.cfg.accel_noise_std, size=3)
        n_w = float(self.rng.normal(0.0, self.cfg.gyro_noise_std))
        return np.array([
            ax_true + self.cfg.accel_bias + n_a[0],
            ay_true + self.cfg.accel_bias + n_a[1],
            az_true + self.cfg.accel_bias + n_a[2],
            wz_true + self.cfg.gyro_bias + n_w,
        ], dtype=float)


class VirtualAdmittanceTail:
    """Lagrangiano continuo reducido (24 vértebras -> 2 segmentos, Pitch + Yaw)."""

    def __init__(self, cfg: TailConfig, imu_cfg: IMUConfig = IMUConfig()):
        self.cfg = cfg
        self.imu_cfg = imu_cfg

        n_tot = cfg.n_total
        n_prox = cfg.n_prox
        self.h_arr = np.array([cfg.h_prox if i < n_prox else cfg.h_dist for i in range(n_tot)])
        self.m_arr = cfg.masses
        self.s_joint = np.concatenate([[0.0], np.cumsum(self.h_arr[:-1])]) + 0.020
        self.s_com = self.s_joint + 0.5 * self.h_arr
        self.r0 = 0.09 + (cfg.enclosure_depth_mm / 1000.0)
        self.theta0 = np.deg2rad(cfg.mount_pitch_deg)

        # Brazos efectivos de tendones (espejo de src/cpg.py)
        self.d1_eff = float(np.mean(cfg.d1_arr))
        self.d2_eff = float(np.mean(cfg.d2_arr))
        self.d12_eff = cfg.d12_base + 0.001

        # Ganancia de salida yaw (evita doble conteo con la compliancia física del tendón)
        self.yaw_out_gain = 0.75

        # Jacobianos exactos de la cadena de 24 vértebras en curvatura constante
        J_y, J_th_y = self._build_jacobians(n_tot, n_prox, parity=1)
        J_p, J_th_p = self._build_jacobians(n_tot, n_prox, parity=0)
        self.J_p = J_p
        self.J_th_p = J_th_p
        self.J_th_y = J_th_y

        I_link = self.m_arr * (self.h_arr ** 2) / 12.0
        self.M_trans_y = (J_y.T * self.m_arr) @ J_y
        self.M_y = self.M_trans_y + (J_th_y.T * I_link) @ J_th_y
        self.M_y_inv = np.linalg.inv(self.M_y)
        self.M = self.M_y  # Expuesto para inspección y pruebas unitarias

        self.M_p = (J_p.T * self.m_arr) @ J_p + (J_th_p.T * I_link) @ J_th_p
        self.M_p_inv = np.linalg.inv(self.M_p)

        # Matriz geométrica gravitatoria exacta: K_g = g_par * G_y (incluye acoplamiento)
        mass_after = np.array([np.sum(self.m_arr[j + 1:]) for j in range(n_tot)])
        self.W_grav = self.h_arr * (0.5 * self.m_arr + mass_after)
        self.G_y = (J_th_y.T * self.W_grav) @ J_th_y

        # Vectores de proyección inercial exactos para ay y alpha_z
        self.b_a = J_y.T @ self.m_arr
        self.b_s = J_y.T @ (self.m_arr * self.s_com)

        # Rigidez TPU y amortiguamiento calibrado (evita resonancia en caminata 0.95 Hz)
        n_j_prox = n_prox // 2
        n_j_dist = (n_tot - n_prox) // 2
        self.K_tpu_y = np.diag([
            float(np.sum(cfg.stiff_prox[1::2]) / (n_j_prox ** 2)),
            float(np.sum(cfg.stiff_dist[1::2]) / (n_j_dist ** 2)),
        ])
        self.K_tpu_p = np.diag([
            float(np.sum(cfg.stiff_prox[0::2]) / (n_j_prox ** 2)),
            float(np.sum(cfg.stiff_dist[0::2]) / (n_j_dist ** 2)),
        ])

        b_p1, b_p2 = 25.0, 10.0  # b_virt de simulate.py (2 tendones por eje)
        c_ten = np.array([
            [2.0 * b_p1 * self.d1_eff**2 + 2.0 * b_p2 * self.d12_eff**2, 2.0 * b_p2 * self.d12_eff * self.d2_eff],
            [2.0 * b_p2 * self.d12_eff * self.d2_eff, 2.0 * b_p2 * self.d2_eff**2],
        ], dtype=float)
        self.C_yaw = 1.45 * (np.diag([
            float(np.sum(cfg.damp_prox[1::2]) / (n_j_prox ** 2)),
            float(np.sum(cfg.damp_dist[1::2]) / (n_j_dist ** 2)),
        ]) + c_ten)
        self.C_pitch = 1.25 * (np.diag([
            float(np.sum(cfg.damp_prox[0::2]) / (n_j_prox ** 2)),
            float(np.sum(cfg.damp_dist[0::2]) / (n_j_dist ** 2)),
        ]) + c_ten)

        self.reset()

    def _build_jacobians(self, n_tot: int, n_prox: int, parity: int) -> tuple[np.ndarray, np.ndarray]:
        prox_idx = [k for k in range(n_prox) if k % 2 == parity]
        dist_idx = [k for k in range(n_prox, n_tot) if k % 2 == parity]
        J_pos = np.zeros((n_tot, 2), dtype=float)
        J_ang = np.zeros((n_tot, 2), dtype=float)
        for i in range(n_tot):
            for k in prox_idx:
                if k <= i:
                    J_pos[i, 0] += (self.s_com[i] - self.s_joint[k]) / len(prox_idx)
                    J_ang[i, 0] += 1.0 / len(prox_idx)
            for k in dist_idx:
                if k <= i:
                    J_pos[i, 1] += (self.s_com[i] - self.s_joint[k]) / len(dist_idx)
                    J_ang[i, 1] += 1.0 / len(dist_idx)
        return J_pos, J_ang

    def reset(self) -> None:
        # Inicio en cero (coincide con pose inicial de MuJoCo y elimina el pico de 2.55 N·m en t=0)
        self.yaw_state = np.zeros(4, dtype=float)
        self.pitch_state = np.zeros(4, dtype=float)
        self._a_filt = np.zeros(3, dtype=float)
        self._wz_filt = 0.0
        self._wz_prev = 0.0
        self._az_hat = 0.0

    def _filter_imu(self, imu_meas: np.ndarray, dt: float) -> tuple[np.ndarray, float, float]:
        wa = 2.0 * np.pi * self.imu_cfg.lp_accel_hz
        alpha_a = (wa * dt) / (1.0 + wa * dt)
        self._a_filt += alpha_a * (imu_meas[:3] - self._a_filt)

        wg = 2.0 * np.pi * self.imu_cfg.lp_gyro_hz
        alpha_g = (wg * dt) / (1.0 + wg * dt)
        self._wz_prev = self._wz_filt
        self._wz_filt += alpha_g * (imu_meas[3] - self._wz_filt)
        self._az_hat = (self._wz_filt - self._wz_prev) / max(dt, 1e-6)
        return self._a_filt, self._wz_filt, self._az_hat

    def _pitch_deriv(self, s: np.ndarray, ax: float, az: float, wz: float) -> np.ndarray:
        q, dq = s[:2], s[2:]
        psi = self.theta0 - (self.J_th_p @ q)
        x_pos = self.r0 + self.s_com * np.cos(psi)
        f_perp = self.m_arr * (
            (-ax + (wz ** 2) * x_pos) * np.sin(psi) - (9.81 + az) * np.cos(psi)
        )
        tau = self.J_p.T @ f_perp - self.K_tpu_p @ q - self.C_pitch @ dq
        return np.concatenate([dq, self.M_p_inv @ tau])

    def _yaw_deriv(
        self, s: np.ndarray, ay: float, az: float, wz: float, alpha_z: float, sag_angle: float
    ) -> np.ndarray:
        q, dq = s[:2], s[2:]
        sin_s = float(np.sin(np.clip(sag_angle, 0.2, 1.55)))
        cos_s = float(np.cos(np.clip(sag_angle, 0.1, 1.55)))

        g_par = max(0.5, 9.81 + az) * sin_s
        wz2 = wz ** 2
        # Estabilización centrífuga axial (sin sobre-ablandamiento negativo)
        x_pos = self.r0 + self.s_com * cos_s
        mx_after = np.array([np.sum(self.m_arr[j + 1:] * x_pos[j + 1:]) for j in range(len(self.m_arr))])
        w_cent = self.h_arr * (0.5 * self.m_arr * x_pos + mx_after)
        K_cent_ax = wz2 * cos_s * ((self.J_th_y.T * w_cent) @ self.J_th_y)

        K_eff = self.K_tpu_y + g_par * self.G_y + 0.35 * K_cent_ax
        tau_in = -self.b_a * (ay + self.r0 * alpha_z) - self.b_s * cos_s * alpha_z
        ddq = self.M_y_inv @ (tau_in - self.C_yaw @ dq - K_eff @ q)
        return np.concatenate([dq, ddq])

    @staticmethod
    def _rk4(state: np.ndarray, dt: float, deriv_fn) -> np.ndarray:
        k1 = deriv_fn(state)
        k2 = deriv_fn(state + 0.5 * dt * k1)
        k3 = deriv_fn(state + 0.5 * dt * k2)
        k4 = deriv_fn(state + dt * k3)
        return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def step(self, imu_meas: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """Avanza el modelo virtual un paso y retorna (dl_adm[8], angles[th1, th2, phi1, phi2])."""
        a_filt, wz, alpha_z = self._filter_imu(imu_meas, dt)
        ax, ay, az = a_filt

        self.pitch_state = self._rk4(
            self.pitch_state, dt, lambda s: self._pitch_deriv(s, ax, az, wz)
        )
        self.pitch_state[0] = float(np.clip(self.pitch_state[0], -0.85, 1.20))
        self.pitch_state[1] = float(np.clip(self.pitch_state[1], -0.85, 1.20))

        # Ángulo medio de caída ponderado por momento estático
        psi = self.theta0 - (self.J_th_p @ self.pitch_state[:2])
        weights = self.m_arr * self.s_com
        sag_angle = float(np.sum(weights * psi) / np.sum(weights))

        self.yaw_state = self._rk4(
            self.yaw_state, dt, lambda s: self._yaw_deriv(s, ay, az, wz, alpha_z, sag_angle)
        )
        self.yaw_state[0] = float(np.clip(self.yaw_state[0], -1.15, 1.15))
        self.yaw_state[1] = float(np.clip(self.yaw_state[1], -1.25, 1.25))

        th_x1, th_x2 = self.pitch_state[0], self.pitch_state[1]
        th_y1 = self.yaw_out_gain * self.yaw_state[0]
        th_y2 = self.yaw_out_gain * self.yaw_state[1]

        dl_adm = np.array([
            -self.d1_eff * th_x1,
            +self.d1_eff * th_x1,
            -self.d1_eff * th_y1,
            +self.d1_eff * th_y1,
            -self.d12_eff * th_x1 - self.d2_eff * th_x2,
            +self.d12_eff * th_x1 + self.d2_eff * th_x2,
            -self.d12_eff * th_y1 - self.d2_eff * th_y2,
            +self.d12_eff * th_y1 + self.d2_eff * th_y2,
        ], dtype=float)
        return dl_adm, np.array([th_x1, th_x2, th_y1, th_y2], dtype=float)


def _run_mode(cfg: TailConfig, mode: str, duration: float = 10.0, seed: int = 42) -> dict:
    """Ejecuta un modo en MuJoCo: 'ideal_passive' | 'servo_admittance' | 'servo_locked'."""
    model, data, act_pelvis, act_ten, tip_id, L0 = _setup_model(cfg)
    pelvis_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")

    imu_cfg = IMUConfig()
    imu = NoisyIMUSensor(imu_cfg, seed=seed)
    adm = VirtualAdmittanceTail(cfg, imu_cfg)

    n_steps = int(round(duration / cfg.dt))
    imu_stride = max(1, int(round(imu_cfg.sample_dt / cfg.dt)))  # 250 Hz
    log_stride = 5

    n_logs = (n_steps + log_stride - 1) // log_stride
    t_arr = np.zeros(n_logs)
    tip_y_rel = np.zeros(n_logs)
    tip_z_rel = np.zeros(n_logs)
    tau_prox = np.zeros(n_logs)
    dl_cmd = np.zeros(8, dtype=float)

    j = 0
    for step in range(n_steps):
        t_now = step * cfg.dt
        pelvis_cmd, *_ = scenario_inputs(t_now % 20.0)

        if mode == "ideal_passive":
            lam = 0.0
            dl_cmd[:] = 0.0
        elif mode == "servo_locked":
            lam = 1.0
            dl_cmd[:] = 0.0
        elif mode == "servo_admittance":
            lam = 1.0  # Servo no reversible siempre en posición rígida
            if step % imu_stride == 0:
                yaw = float(data.qpos[3])
                c, s = np.cos(yaw), np.sin(yaw)
                ax_b = c * data.qacc[0] + s * data.qacc[1]
                ay_b = -s * data.qacc[0] + c * data.qacc[1]
                az_b = float(data.qacc[2])
                wz_b = float(data.qvel[3])
                meas = imu.read(ax_b, ay_b, az_b, wz_b)
                dl_cmd, _ = adm.step(meas, imu_cfg.sample_dt)
        else:
            raise ValueError(f"Modo desconocido: {mode}")

        ctrl_out = SimpleNamespace(pelvis_cmd=pelvis_cmd, lam=lam, dl_ref=dl_cmd)
        _, torques = _apply_control_step(model, data, act_pelvis, act_ten, L0, ctrl_out, cfg)

        if step % log_stride == 0 and j < n_logs:
            p_pos = data.xpos[pelvis_id]
            p_mat = data.xmat[pelvis_id].reshape(3, 3)
            tip_local = p_mat.T @ (data.site_xpos[tip_id] - p_pos)
            t_arr[j] = t_now
            tip_y_rel[j] = tip_local[1]
            tip_z_rel[j] = tip_local[2]
            tau_prox[j] = float(np.max(torques[:2]))
            j += 1

    return {"t": t_arr, "tip_y": tip_y_rel, "tip_z": tip_z_rel, "tau_prox": tau_prox}


def run_admittance_benchmark(cfg: TailConfig = TailConfig(), duration: float = 10.0, export_png: bool = True) -> dict:
    """Compara cola pasiva ideal vs servo STS3215 con y sin Admitancia Virtual."""
    t0 = time.perf_counter()
    res_ideal = _run_mode(cfg, "ideal_passive", duration=duration)
    res_adm = _run_mode(cfg, "servo_admittance", duration=duration)
    res_lock = _run_mode(cfg, "servo_locked", duration=duration)
    elapsed = time.perf_counter() - t0

    mask = res_ideal["t"] >= 2.0  # Ventana de giros de gameplay + caminata
    y_ideal = res_ideal["tip_y"][mask]
    y_adm = res_adm["tip_y"][mask]
    y_lock = res_lock["tip_y"][mask]

    rmse_adm_cm = float(np.sqrt(np.mean((y_adm - y_ideal) ** 2)) * 100.0)
    rmse_lock_cm = float(np.sqrt(np.mean((y_lock - y_ideal) ** 2)) * 100.0)
    corr_adm = float(np.corrcoef(y_adm, y_ideal)[0, 1])
    peak_tau_adm = float(np.max(res_adm["tau_prox"][mask]))

    if export_png:
        out_png = Path("results/admittance_validation.png")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        t = res_ideal["t"]

        fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), dpi=140, sharex=True)
        fig.suptitle(
            "Validación Admitancia Virtual por IMU (250 Hz, ICM-42688-P ruidosa vs Física Pasiva)",
            fontsize=11.5, fontweight="bold",
        )

        ax = axes[0]
        ax.plot(t, res_ideal["tip_y"] * 100, color="#111827", lw=2.2, label="Física pasiva ideal (MuJoCo λ=0)")
        ax.plot(t, res_adm["tip_y"] * 100, color="#d97706", lw=1.8, ls="--",
                label=f"Servo rígido + Admitancia IMU (r={corr_adm:.2f}, RMSE={rmse_adm_cm:.1f} cm)")
        ax.plot(t, res_lock["tip_y"] * 100, color="#dc2626", lw=1.3, alpha=0.75,
                label=f"Servo rígido SIN Admitancia (RMSE={rmse_lock_cm:.1f} cm)")
        ax.axvspan(2.0, 5.8, color="#fef3c7", alpha=0.45, label="Giros gameplay")
        ax.axvspan(6.2, 9.8, color="#dcfce7", alpha=0.45, label="Caminata")
        ax.set_ylabel("Balanceo lateral punta [cm]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, loc="upper right")

        ax = axes[1]
        ax.plot(t, res_adm["tau_prox"], color="#2563eb", lw=1.6, label="Torque proximal (Admitancia)")
        ax.axhline(cfg.servo_cont_torque_nm, color="#059669", ls=":", lw=1.6,
                   label=f"Límite continuo STS3215 ({cfg.servo_cont_torque_nm:.2f} N·m)")
        ax.set_xlabel("Tiempo [s]")
        ax.set_ylabel("Torque motor proximal [N·m]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

        plt.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)

    return {
        "elapsed_s": elapsed,
        "rmse_adm_cm": rmse_adm_cm,
        "rmse_lock_cm": rmse_lock_cm,
        "corr_adm": corr_adm,
        "peak_tau_adm": peak_tau_adm,
    }


if __name__ == "__main__":
    stats = run_admittance_benchmark()
    print("\n" + "=" * 74)
    print(f" BENCHMARK ADMITANCIA VIRTUAL POR IMU (3 corridas en {stats['elapsed_s']:.2f} s)")
    print("=" * 74)
    print(f" Correlación vs física pasiva ideal   : r = {stats['corr_adm']:.3f}")
    print(f" Error lateral SIN Admitancia (rígido): {stats['rmse_lock_cm']:.2f} cm RMSE")
    print(f" Error lateral CON Admitancia IMU     : {stats['rmse_adm_cm']:.2f} cm RMSE")
    print(f" Torque pico en STS3215 (modo pasivo) : {stats['peak_tau_adm']:.2f} N·m")
    print(" Gráfica guardada en: results/admittance_validation.png")
    print("=" * 74 + "\n")