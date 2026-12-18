"""Configuración física y límites de ingeniería — Cola King (Escala 1:1, 1.85 m)."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TailConfig:
    # Geometría calibrada al usuario (1.85 m)
    user_height: float = 1.85           # Estatura [m]
    sacrum_height: float = 0.95         # Altura del sacro al suelo [m]
    mount_pitch_deg: float = 64.0       # Caída anatómica en reposo [deg]
    enclosure_depth_mm: float = 68.0    # Caja lumbar directa (sin curvas de 90°)

    # Columna vertebral articulada (24 vértebras ortogonales alternadas)
    n_prox: int = 12
    n_dist: int = 12
    h_prox: float = 0.035               # Paso proximal [m] -> 42.0 cm
    h_dist: float = 0.028               # Paso distal [m]   -> 33.6 cm (total 75.6 cm)
    m_prox_total: float = 0.300         # Masa segmento proximal [kg]
    m_dist_total: float = 0.180         # Masa segmento distal [kg] (total 480 g)

    # Perfil cónico de radios de tendón [m]
    d1_start: float = 0.028
    d1_end: float = 0.018
    d2_start: float = 0.015
    d2_end: float = 0.009
    d12_base: float = 0.004             # Paso interior cables distales en seg 1 [m]
    guide_margin_frac: float = 0.12     # Posición relativa de doble guía PTFE por vértebra

    # Rigidez [N·m/rad] y amortiguamiento [N·m·s/rad] graduados de anillos TPU
    stiff_prox_range: tuple[float, float] = (0.45, 0.18)
    stiff_dist_range: tuple[float, float] = (0.16, 0.06)
    damp_prox_range: tuple[float, float] = (0.090, 0.045)
    damp_dist_range: tuple[float, float] = (0.038, 0.016)

    # Transmisión y actuadores (4x Feetech STS3215 @ 12 V, salida directa)
    pulley_r: float = 0.012             # Radio efectivo de polea [m]
    eta_mech: float = 0.85              # Eficiencia mecánica (guías PTFE directas)
    servo_cont_torque_nm: float = 0.98  # ~10 kg·cm continuos
    servo_stall_torque_nm: float = 2.94 # ~30 kg·cm pico/bloqueo
    preload_passive_prox: float = 0.50  # Pretensión antiholgura en reposo [N]
    preload_passive_dist: float = 0.35
    preload_active_prox: float = 4.00   # Pretensión en combate [N]
    preload_active_dist: float = 2.50

    # Integración física MuJoCo
    dt: float = 0.002

    @property
    def n_total(self) -> int:
        return self.n_prox + self.n_dist

    @property
    def L1(self) -> float:
        return self.n_prox * self.h_prox

    @property
    def L2(self) -> float:
        return self.n_dist * self.h_dist

    @property
    def d1_arr(self) -> np.ndarray:
        return np.linspace(self.d1_start, self.d1_end, self.n_prox)

    @property
    def d2_arr(self) -> np.ndarray:
        return np.linspace(self.d2_start, self.d2_end, self.n_dist)

    @property
    def masses(self) -> np.ndarray:
        m_p = np.linspace(0.032, 0.018, self.n_prox)
        m_p *= self.m_prox_total / np.sum(m_p)
        m_d = np.linspace(0.020, 0.010, self.n_dist)
        m_d *= self.m_dist_total / np.sum(m_d)
        return np.concatenate([m_p, m_d])

    @property
    def stiff_prox(self) -> np.ndarray:
        return np.linspace(*self.stiff_prox_range, self.n_prox)

    @property
    def stiff_dist(self) -> np.ndarray:
        return np.linspace(*self.stiff_dist_range, self.n_dist)

    @property
    def damp_prox(self) -> np.ndarray:
        return np.linspace(*self.damp_prox_range, self.n_prox)

    @property
    def damp_dist(self) -> np.ndarray:
        return np.linspace(*self.damp_dist_range, self.n_dist)

    def anti_buckling_margin(self, axial_load_prox_N: float = 55.0) -> float:
        """Razón mínima k_tpu / |k_neg| en el tramo proximal (> 1.0 = sin pandeo)."""
        half_span = self.guide_margin_frac * self.h_prox
        k_neg = 0.5 * axial_load_prox_N * half_span
        return float(np.min(self.stiff_prox) / k_neg)