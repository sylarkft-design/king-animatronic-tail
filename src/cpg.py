"""Controlador híbrido: fusión biométrica (BPM, HRV, IMU), CPG de Hopf y override manual."""

from dataclasses import dataclass
import numpy as np
from src.config import TailConfig

STATE_NAMES = ("Reposo (Pasivo)", "Caminata", "Acecho/Alerta", "Combate King")

# Columnas: [kx1_ref, kx2_ref, mu1, mu2, w1, w2, k21, dpsi, lam_target]
STATE_PARAMS = np.array([
    [-0.10,  0.40, 0.05, 0.10, 2*np.pi*0.30, 2*np.pi*0.30, 2.0, 1.20, 0.00],  # Reposo
    [ 0.45,  0.50, 0.35, 0.70, 2*np.pi*0.95, 2*np.pi*0.95, 4.0, 1.40, 0.25],  # Caminata
    [ 0.95,  0.35, 0.06, 1.50, 2*np.pi*0.40, 2*np.pi*2.05, 0.0, 1.40, 0.85],  # Acecho
    [ 2.70, -0.95, 0.75, 1.60, 2*np.pi*1.30, 2*np.pi*1.30, 5.5, 1.45, 1.00],  # Combate
])


def quintic_step(u: float) -> float:
    """Polinomio de mínimo jerk (C2 continuo) entre 0 y 1."""
    u = float(np.clip(u, 0.0, 1.0))
    return 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5


def smooth_pulse(t: float, t0: float, t1: float, ramp: float = 0.5) -> float:
    return quintic_step((t - t0) / ramp) * quintic_step((t1 - t) / ramp)


@dataclass
class StepOutput:
    phase_label: str
    pelvis_cmd: np.ndarray   # [px, py, pz, pyaw]
    bpm: float
    rmssd: float
    imu_act: float
    arousal: float
    lam: float               # Autoridad de impedancia [0 = pasivo, 1 = activo]
    dl_ref: np.ndarray       # Variación objetivo de los 8 tendones [m]
    cpg_xy: np.ndarray       # [x1, y1, x2, y2] para retrato de fase


def compute_biometric_state(bpm: float, rmssd: float, imu_act: float):
    """Mapea BPM, HRV (RMSSD) y actividad IMU a arousal continuo y pesos de 4 estados."""
    z_bpm = float(np.clip((bpm - 65.0) / 75.0, 0.0, 1.0))
    z_hrv = float(np.clip((75.0 - rmssd) / 60.0, 0.0, 1.0))
    arousal = float(np.clip(0.45 * z_bpm + 0.55 * z_hrv - 0.35 * imu_act, 0.0, 1.0))

    scores = np.array([
        np.exp(-((arousal - 0.05) / 0.18)**2) * (1.0 - 0.90 * imu_act),
        3.0 * max(0.0, imu_act - 0.25) * np.exp(-((arousal - 0.10) / 0.35)**2),
        np.exp(-((arousal - 0.60) / 0.18)**2) * (1.0 - 0.70 * imu_act),
        np.exp(-((arousal - 0.95) / 0.18)**2),
    ])
    weights = scores / (np.sum(scores) + 1e-9)
    return arousal, weights


def scenario_inputs(t_loop: float):
    """Perfil de 20 s: Reposo -> Giros pasivos -> Caminata -> Acecho -> Combate+Latigazo -> Relajación."""
    knots = np.array([0.0,  2.0,  5.6,  6.4,  9.6, 10.4, 13.1, 13.9, 17.6, 18.8, 20.0])
    bpm_k = np.array([68.,  70.,  72.,  92.,  92., 108., 108., 138., 138.,  70.,  68.])
    hrv_k = np.array([75.,  73.,  72.,  56.,  56.,  32.,  32.,  17.,  17.,  74.,  75.])
    imu_k = np.array([0.0, 0.15, 0.15, 0.85, 0.85, 0.05, 0.05, 0.10, 0.10,  0.0,  0.0])

    bpm = float(np.interp(t_loop, knots, bpm_k))
    rmssd = float(np.interp(t_loop, knots, hrv_k))
    imu_act = float(np.interp(t_loop, knots, imu_k))

    # Cinemática de pelvis simulada (giros de gameplay + paso de caminata)
    px, py, pz, pyaw = 0.0, 0.0, 0.0, 0.0
    w_turn = smooth_pulse(t_loop, 2.0, 5.8, ramp=0.45)
    if w_turn > 0.0:
        tau = t_loop - 2.0
        pyaw += w_turn * np.deg2rad(55.0) * np.sin(2 * np.pi * 0.55 * tau)
        py += w_turn * 0.22 * np.sin(2 * np.pi * 0.35 * tau)

    w_walk = smooth_pulse(t_loop, 6.2, 9.8, ramp=0.50)
    if w_walk > 0.0:
        tau = t_loop - 6.2
        pz += w_walk * 0.028 * np.sin(2 * np.pi * 1.90 * tau)
        py += w_walk * 0.045 * np.sin(2 * np.pi * 0.95 * tau)
        pyaw += w_walk * np.deg2rad(11.0) * np.sin(2 * np.pi * 0.95 * tau)

    return np.array([px, py, pz, pyaw]), bpm, rmssd, imu_act


class HybridTailController:
    """CPG con 2 osciladores de Hopf acoplados + filtro postural de 2.º orden + autoridad lambda."""

    def __init__(self, cfg: TailConfig):
        self.cfg = cfg
        self.d1_eff = float(np.mean(cfg.d1_arr))
        self.d2_eff = float(np.mean(cfg.d2_arr))
        self.d12_eff = cfg.d12_base + 0.001
        self.reset()

    def reset(self):
        # Estado: [x1, y1, x2, y2, b1, vb1, b2, vb2]
        self.state = np.array([0.05, 0.0, 0.10, 0.0, -0.10, 0.0, 0.40, 0.0], dtype=float)
        self.lam = 0.0

    @staticmethod
    def _derivatives(s: np.ndarray, p: np.ndarray, alpha: float = 5.0, wn: float = 6.5) -> np.ndarray:
        x1, y1, x2, y2, b1, vb1, b2, vb2 = s
        kx1_ref, kx2_ref, mu1, mu2, w1, w2, k21, dpsi = p[:8]
        eps = 1e-4

        r1, r2 = np.hypot(x1, y1), np.hypot(x2, y2)
        rad1 = alpha * (mu1 - r1) / (r1 + eps)
        dx1 = rad1 * x1 - w1 * y1
        dy1 = rad1 * y1 + w1 * x1

        u1, v1 = x1 / (r1 + eps), y1 / (r1 + eps)
        cd, sd = np.cos(dpsi), np.sin(dpsi)
        cx2 = k21 * (r2 * (u1 * cd + v1 * sd) - x2)
        cy2 = k21 * (r2 * (-u1 * sd + v1 * cd) - y2)

        rad2 = alpha * (mu2 - r2) / (r2 + eps)
        dx2 = rad2 * x2 - w2 * y2 + cx2
        dy2 = rad2 * y2 + w2 * x2 + cy2

        return np.array([
            dx1, dy1, dx2, dy2,
            vb1, wn**2 * (kx1_ref - b1) - 2.0 * wn * vb1,
            vb2, wn**2 * (kx2_ref - b2) - 2.0 * wn * vb2,
        ])

    def step(self, t_loop: float, dt: float) -> StepOutput:
        pelvis_cmd, bpm, rmssd, imu_act = scenario_inputs(t_loop)
        arousal, weights = compute_biometric_state(bpm, rmssd, imu_act)

        p_blend = weights @ STATE_PARAMS
        lam_ref = float(p_blend[8])

        # Integración RK4 del CPG
        k1 = self._derivatives(self.state, p_blend)
        k2 = self._derivatives(self.state + 0.5 * dt * k1, p_blend)
        k3 = self._derivatives(self.state + 0.5 * dt * k2, p_blend)
        k4 = self._derivatives(self.state + dt * k3, p_blend)
        self.state = self.state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        x1, y1, x2, y2, b1, _, b2, _ = self.state
        kx1, ky1 = b1 + 0.10 * y1, x1
        kx2, ky2 = b2 - 0.08 * y2, x2

        phase_label = STATE_NAMES[int(np.argmax(weights))]
        if phase_label == "Reposo (Pasivo)" and 2.0 <= t_loop <= 5.8:
            phase_label = "Gameplay Pasivo (Inercia)"

        # Override manual C2: Latigazo de combate en t = 15.2 - 16.05 s
        if 15.2 <= t_loop <= 16.05:
            u = (t_loop - 15.2) / 0.85
            wm = quintic_step(u / 0.22) * quintic_step((1.0 - u) / 0.22)
            s1 = quintic_step(u)
            s2 = quintic_step((u - 0.12) / 0.88)
            kx1 = (1.0 - wm) * kx1 + wm * 2.30
            ky1 = (1.0 - wm) * ky1 + wm * (1.20 * (2.0 * s1 - 1.0))
            kx2 = (1.0 - wm) * kx2 + wm * (-0.45)
            ky2 = (1.0 - wm) * ky2 + wm * (2.20 * (2.0 * s2 - 1.0))
            lam_ref = max(lam_ref, wm)
            if wm > 0.35:
                phase_label = "MANUAL: Latigazo King"

        # Suavizado de autoridad lambda(t) para evitar saltos de ganancia
        self.lam += (lam_ref - self.lam) * min(1.0, dt / 0.15)
        self.lam = float(np.clip(self.lam, 0.0, 1.0))

        # Mapeo a longitudes de los 8 tendones (4 pares antagónicos desacoplados)
        th_x1, th_y1 = kx1 * self.cfg.L1, ky1 * self.cfg.L1
        th_x2, th_y2 = kx2 * self.cfg.L2, ky2 * self.cfg.L2
        dl_ref = np.array([
            -self.d1_eff * th_x1,
            +self.d1_eff * th_x1,
            -self.d1_eff * th_y1,
            +self.d1_eff * th_y1,
            -self.d12_eff * th_x1 - self.d2_eff * th_x2,
            +self.d12_eff * th_x1 + self.d2_eff * th_x2,
            -self.d12_eff * th_y1 - self.d2_eff * th_y2,
            +self.d12_eff * th_y1 + self.d2_eff * th_y2,
        ])

        return StepOutput(
            phase_label=phase_label,
            pelvis_cmd=pelvis_cmd,
            bpm=bpm,
            rmssd=rmssd,
            imu_act=imu_act,
            arousal=arousal,
            lam=self.lam,
            dl_ref=dl_ref,
            cpg_xy=np.array([x1, y1, x2, y2]),
        )