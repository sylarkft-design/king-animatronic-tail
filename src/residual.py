"""Dinámica Residual Sim-to-Real (v2.0) en NumPy puro + Estudio de Ablación en MuJoCo.

Crea una planta MuJoCo perturbada ("cola real" con espuma, pelaje, fricción seca de
Coulomb y elasticidad de tendones) y compara 3 controladores en una maniobra no vista:
  1. Nominal (solo cinemática de diseño)
  2. ML Puro Caja Negra (Random Fourier Features + Ridge, sin prior físico)
  3. Híbrido (Cinemática nominal + Residuo Physics-Informed + RFF, ~2.2 KB para ESP32-S3)
"""

from dataclasses import dataclass
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from src.config import TailConfig
from src.cpg import quintic_step
from src.simulate import _setup_model


@dataclass(frozen=True)
class RealPlantConfig:
    """Perturbaciones no modeladas de la cola física vestida con espuma EVA y pelaje."""
    mass_scale: float = 1.40         # +40% masa (espuma + pelaje)
    inertia_scale: float = 1.55      # +55% inercia rotacional por mayor diámetro externo
    stiff_scale: float = 1.65        # +65% rigidez por funda de espuma y TPU real
    damp_scale: float = 2.40         # 2.4x amortiguamiento viscoelástico + arrastre
    friction_scale: float = 12.0     # 12x fricción seca de Coulomb / stiction en guías
    cable_stiff_scale: float = 0.35  # Elasticidad real de Dyneema + flexión carcasa PETG
    cable_damp_scale: float = 0.60   # Amortiguamiento efectivo de transmisión
    eta_real: float = 0.72           # Eficiencia mecánica real (Capstan + PTFE bajo carga)


def _kinematic_matrix(cfg: TailConfig) -> np.ndarray:
    """Matriz lineal A_kin (4x4) que mapea q=[th_x1, th_y1, th_x2, th_y2] -> u_nom[4]."""
    d1 = float(np.mean(cfg.d1_arr))
    d2 = float(np.mean(cfg.d2_arr))
    d12 = cfg.d12_base + 0.001
    return np.array([
        [d1,  0.0, 0.0, 0.0],
        [0.0, d1,  0.0, 0.0],
        [d12, 0.0, d2,  0.0],
        [0.0, d12, 0.0, d2],
    ], dtype=float)


def nominal_kinematics(cfg: TailConfig, q: np.ndarray) -> np.ndarray:
    """Mapeo cinemático nominal q (4,) o (N,4) -> comandos de pares antagónicos u (4,) o (N,4)."""
    return q @ _kinematic_matrix(cfg).T


def u_to_dl(u: np.ndarray) -> np.ndarray:
    """Expande 4 comandos antagónicos [u_x1, u_y1, u_x2, u_y2] a los 8 tendones de MuJoCo."""
    return np.array([
        -u[0], +u[0],
        -u[1], +u[1],
        -u[2], +u[2],
        -u[3], +u[3],
    ], dtype=float)


def _build_plant(cfg: TailConfig, plant_cfg: RealPlantConfig | None):
    """Construye MuJoCo nominal (plant_cfg=None) o perturbado con espuma/pelaje/fricción."""
    model, data, act_pelvis, act_ten, tip_id, L0 = _setup_model(cfg)

    j_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{i}") for i in range(cfg.n_total)]
    b_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"v_{i}") for i in range(cfg.n_total)]

    if plant_cfg is not None:
        for bid in b_ids:
            model.body_mass[bid] *= plant_cfg.mass_scale
            model.body_inertia[bid] *= plant_cfg.inertia_scale
        for jid in j_ids:
            dof = int(model.jnt_dofadr[jid])
            model.jnt_stiffness[jid] *= plant_cfg.stiff_scale
            model.dof_damping[dof] *= plant_cfg.damp_scale
            model.dof_frictionloss[dof] *= plant_cfg.friction_scale
        mujoco.mj_setConst(model, data)
        mujoco.mj_forward(model, data)

    qpos_groups = (
        np.array([model.jnt_qposadr[j_ids[i]] for i in range(0, cfg.n_prox, 2)]),
        np.array([model.jnt_qposadr[j_ids[i]] for i in range(1, cfg.n_prox, 2)]),
        np.array([model.jnt_qposadr[j_ids[i]] for i in range(cfg.n_prox, cfg.n_total, 2)]),
        np.array([model.jnt_qposadr[j_ids[i]] for i in range(cfg.n_prox + 1, cfg.n_total, 2)]),
    )
    dof_groups = (
        np.array([model.jnt_dofadr[j_ids[i]] for i in range(0, cfg.n_prox, 2)]),
        np.array([model.jnt_dofadr[j_ids[i]] for i in range(1, cfg.n_prox, 2)]),
        np.array([model.jnt_dofadr[j_ids[i]] for i in range(cfg.n_prox, cfg.n_total, 2)]),
        np.array([model.jnt_dofadr[j_ids[i]] for i in range(cfg.n_prox + 1, cfg.n_total, 2)]),
    )
    return model, data, act_pelvis, act_ten, tip_id, L0, qpos_groups, dof_groups


def _read_segment_state(data, qpos_groups, dof_groups) -> tuple[np.ndarray, np.ndarray]:
    """Extrae ángulos y velocidades efectivas [th_x1, th_y1, th_x2, th_y2] de las 24 juntas."""
    # Eje pitch (0 1 0): rotación positiva baja hacia -Z, por lo que elevar (+th_x) es signo negativo
    q = np.array([
        -float(np.sum(data.qpos[qpos_groups[0]])),
        +float(np.sum(data.qpos[qpos_groups[1]])),
        -float(np.sum(data.qpos[qpos_groups[2]])),
        +float(np.sum(data.qpos[qpos_groups[3]])),
    ], dtype=float)
    dq = np.array([
        -float(np.sum(data.qvel[dof_groups[0]])),
        +float(np.sum(data.qvel[dof_groups[1]])),
        -float(np.sum(data.qvel[dof_groups[2]])),
        +float(np.sum(data.qvel[dof_groups[3]])),
    ], dtype=float)
    return q, dq


def _step_plant(
    model, data, act_pelvis, act_ten, L0, u_cmd: np.ndarray,
    cfg: TailConfig, plant_cfg: RealPlantConfig | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Aplica el comando antagónico u_cmd[4] con la elasticidad de cable correspondiente."""
    kp_base = np.array([24000, 24000, 19000, 19000, 7500, 7500, 6500, 6500], dtype=float)
    kd_base = np.array([460,   460,   380,   380,   160,  160,  140,  140],  dtype=float)
    t0_act = np.array([cfg.preload_active_prox] * 4 + [cfg.preload_active_dist] * 4, dtype=float)

    k_s = plant_cfg.cable_stiff_scale if plant_cfg is not None else 1.0
    d_s = plant_cfg.cable_damp_scale if plant_cfg is not None else 1.0
    eta = plant_cfg.eta_real if plant_cfg is not None else cfg.eta_mech

    for aid in act_pelvis:
        data.ctrl[aid] = 0.0

    dl_cmd = u_to_dl(np.clip(u_cmd, -0.048, 0.048))
    for idx, aid in enumerate(act_ten):
        kp = kp_base[idx] * k_s
        kd = kd_base[idx] * d_s
        model.actuator_gainprm[aid, 0] = kp
        model.actuator_biasprm[aid, 0] = -t0_act[idx]
        model.actuator_biasprm[aid, 1] = -kp
        model.actuator_biasprm[aid, 2] = -kd
        data.ctrl[aid] = L0[idx] + dl_cmd[idx]

    mujoco.mj_step(model, data)

    tensions = np.array([-data.actuator_force[aid] for aid in act_ten])
    net_pair = np.array([
        abs(tensions[0] - tensions[1]),
        abs(tensions[2] - tensions[3]),
        abs(tensions[4] - tensions[5]),
        abs(tensions[6] - tensions[7]),
    ])
    torques = (net_pair * cfg.pulley_r) / eta
    return tensions, torques


class PureBlackBoxRFF:
    """Baseline ML puro: Random Fourier Features (aprox. kernel RBF) + Ridge, sin prior físico."""

    def __init__(self, n_features: int = 200, lengthscale: float = 2.0, alpha: float = 1e-2, seed: int = 7):
        self.n_features = n_features
        self.lengthscale = lengthscale
        self.alpha = alpha
        self.rng = np.random.default_rng(seed)
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.weights: np.ndarray | None = None

    def _transform(self, X: np.ndarray) -> np.ndarray:
        Xn = (X - self.x_mean) / self.x_std
        Z = np.cos(Xn @ self.W + self.b) * np.sqrt(2.0 / self.n_features)
        return np.hstack([np.ones((len(X), 1)), Z])

    def fit(self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray, u_target: np.ndarray) -> None:
        X = np.hstack([q, dq, ddq])
        self.x_mean = np.mean(X, axis=0)
        self.x_std = np.std(X, axis=0) + 1e-6
        self.W = self.rng.normal(0.0, 1.0 / self.lengthscale, size=(X.shape[1], self.n_features))
        self.b = self.rng.uniform(0.0, 2.0 * np.pi, size=(1, self.n_features))

        Phi = self._transform(X)
        reg = np.full(Phi.shape[1], self.alpha)
        reg[0] = 1e-6  # No penalizar el sesgo constante
        self.weights = np.linalg.solve(Phi.T @ Phi + np.diag(reg), Phi.T @ u_target)

    def predict(self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
        single = (q.ndim == 1)
        X = np.hstack([np.atleast_2d(q), np.atleast_2d(dq), np.atleast_2d(ddq)])
        out = self._transform(X) @ self.weights
        return out[0] if single else out


class HybridResidualModel:
    """Modelo Híbrido (ESP32-S3 ready): Cinemática nominal + Residuo Physics-Informed + RFF."""

    def __init__(
        self,
        cfg: TailConfig,
        n_rff: int = 120,
        lengthscale: float = 2.2,
        alpha_phys: float = 1e-2,
        alpha_rff: float = 2.5,
        seed: int = 13,
    ):
        self.cfg = cfg
        self.theta0 = np.deg2rad(cfg.mount_pitch_deg)
        self.n_rff = n_rff
        self.lengthscale = lengthscale
        self.alpha_phys = alpha_phys
        self.alpha_rff = alpha_rff
        self.rng = np.random.default_rng(seed)

    def _phys_features(self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
        """20 features físicas no lineales (sin intercepto): elasticidad, gravedad, Coulomb, inercia."""
        ang1 = self.theta0 - q[:, 0:1]
        ang2 = self.theta0 - q[:, 0:1] - q[:, 2:3]
        return np.hstack([
            q,
            np.cos(ang1), np.sin(ang1),
            np.cos(ang2), np.sin(ang2),
            np.tanh(dq / 0.25),   # Fricción seca de Coulomb suavizada (stiction)
            dq,                   # Amortiguamiento viscoso + arrastre de pelaje
            ddq,                  # Inercia adicional (espuma + pelaje)
        ])

    def _design_matrix(self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
        P_raw = self._phys_features(q, dq, ddq)
        P_norm = (P_raw - self.p_mean) / self.p_std
        X = np.hstack([q, dq, ddq])
        X_norm = (X - self.x_mean) / self.x_std
        R = np.cos(X_norm @ self.W + self.b) * np.sqrt(2.0 / self.n_rff)
        return np.hstack([np.ones((len(q), 1)), P_norm, R])

    def fit(self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray, u_applied: np.ndarray) -> None:
        # Objetivo exacto: residuo dinámico r = u_real - u_nominal(q_real)
        r_target = u_applied - nominal_kinematics(self.cfg, q)

        P_raw = self._phys_features(q, dq, ddq)
        self.p_mean = np.mean(P_raw, axis=0)
        self.p_std = np.std(P_raw, axis=0) + 1e-6

        X = np.hstack([q, dq, ddq])
        self.x_mean = np.mean(X, axis=0)
        self.x_std = np.std(X, axis=0) + 1e-6
        self.W = self.rng.normal(0.0, 1.0 / self.lengthscale, size=(X.shape[1], self.n_rff))
        self.b = self.rng.uniform(0.0, 2.0 * np.pi, size=(1, self.n_rff))

        Phi = self._design_matrix(q, dq, ddq)
        n_phys = P_raw.shape[1]
        reg = np.concatenate([
            [1e-6],
            np.full(n_phys, self.alpha_phys),
            np.full(self.n_rff, self.alpha_rff),
        ])
        self.weights = np.linalg.solve(Phi.T @ Phi + np.diag(reg), Phi.T @ r_target)

    @property
    def n_params(self) -> int:
        return int(self.weights.size)

    def predict(self, q: np.ndarray, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
        single = (q.ndim == 1)
        q2, dq2, ddq2 = np.atleast_2d(q), np.atleast_2d(dq), np.atleast_2d(ddq)
        u_nom = nominal_kinematics(self.cfg, q2)
        r_hat = self._design_matrix(q2, dq2, ddq2) @ self.weights
        out = u_nom + r_hat
        return out[0] if single else out


def collect_calibration_data(
    cfg: TailConfig, plant_cfg: RealPlantConfig, duration: float = 16.0
) -> dict:
    """Recoge 16 s de excitación multi-senoidal en la cola física (amplitud baja-media)."""
    model, data, act_pelvis, act_ten, _, L0, q_grp, d_grp = _build_plant(cfg, plant_cfg)
    n_steps = int(round(duration / cfg.dt))
    stride = 5  # 100 Hz

    t_list, q_list, dq_list, u_list = [], [], [], []
    for step in range(n_steps):
        t = step * cfg.dt
        ramp = quintic_step(t / 0.8)
        # Frecuencias inconmensurables para cubrir el espacio de estados sin colinealidad
        u_exc = ramp * np.array([
            0.0115 + 0.0085 * np.sin(2*np.pi*0.37*t) + 0.0040 * np.sin(2*np.pi*0.89*t + 0.7),
            0.0085 * np.sin(2*np.pi*0.43*t + 0.3) + 0.0040 * np.sin(2*np.pi*1.07*t + 1.4),
            0.0045 + 0.0060 * np.sin(2*np.pi*0.53*t + 1.1) + 0.0030 * np.sin(2*np.pi*1.19*t),
            0.0065 * np.sin(2*np.pi*0.61*t + 2.0) + 0.0030 * np.sin(2*np.pi*1.31*t + 0.5),
        ], dtype=float)

        _step_plant(model, data, act_pelvis, act_ten, L0, u_exc, cfg, plant_cfg)

        if step % stride == 0 and t >= 0.8:
            q_m, dq_m = _read_segment_state(data, q_grp, d_grp)
            t_list.append(t)
            q_list.append(q_m)
            dq_list.append(dq_m)
            u_list.append(u_exc)

    dt_log = stride * cfg.dt
    q_arr = np.asarray(q_list, dtype=float)
    dq_arr = np.asarray(dq_list, dtype=float)
    # Suavizado ligero (3 muestras) antes de derivar para evitar picos numéricos de stiction
    kernel = np.array([0.25, 0.50, 0.25])
    dq_smooth = np.column_stack([np.convolve(dq_arr[:, k], kernel, mode="same") for k in range(4)])
    ddq_arr = np.gradient(dq_smooth, dt_log, axis=0)
    return {
        "t": np.asarray(t_list, dtype=float),
        "q": q_arr,
        "dq": dq_arr,
        "ddq": ddq_arr,
        "u": np.asarray(u_list, dtype=float),
    }


def _unseen_test_q(t: float) -> np.ndarray:
    """Trayectoria de prueba no vista (12 s): 0-6.5s Acecho (ID) | 6.5-12s Combate+Latigazo (OOD)."""
    ramp_in = quintic_step(t / 0.7)
    w_ood = quintic_step((t - 6.0) / 1.0)

    # Tramo In-Distribution (amplitud y frecuencia dentro del rango calibrado)
    q_id = np.array([
        0.28 + 0.08 * np.sin(2 * np.pi * 0.45 * t),
        0.28 * np.sin(2 * np.pi * 0.82 * t),
        0.12 - 0.08 * np.cos(2 * np.pi * 0.45 * t),
        0.38 * np.sin(2 * np.pi * 0.82 * t - 1.20),
    ], dtype=float)

    # Tramo Out-of-Distribution (Combate King erguido + latigazo rápido fuera del rango calibrado)
    q_ood = np.array([
        0.72 + 0.08 * np.sin(2 * np.pi * 0.90 * t),
        0.56 * np.sin(2 * np.pi * 1.20 * t),
        -0.30 + 0.10 * np.sin(2 * np.pi * 0.90 * t),
        0.72 * np.sin(2 * np.pi * 1.20 * t - 1.35),
    ], dtype=float)

    return ramp_in * ((1.0 - w_ood) * q_id + w_ood * q_ood)


def eval_test_trajectory(t: float, eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna (q_des, dq_des, ddq_des) exactos mediante diferencias finitas centradas."""
    q0 = _unseen_test_q(t)
    qp = _unseen_test_q(t + eps)
    qm = _unseen_test_q(max(0.0, t - eps))
    if t < eps:
        dq = (qp - q0) / eps
        ddq = np.zeros(4, dtype=float)
    else:
        dq = (qp - qm) / (2.0 * eps)
        ddq = (qp - 2.0 * q0 + qm) / (eps ** 2)
    return q0, dq, ddq


def _rollout_controller(
    cfg: TailConfig,
    plant_cfg: RealPlantConfig | None,
    controller_fn,
    duration: float = 12.0,
) -> dict:
    """Evalúa un controlador en MuJoCo sobre la maniobra de prueba no vista."""
    model, data, act_pelvis, act_ten, _, L0, q_grp, d_grp = _build_plant(cfg, plant_cfg)
    n_steps = int(round(duration / cfg.dt))
    stride = 5
    n_logs = (n_steps + stride - 1) // stride

    t_arr = np.zeros(n_logs)
    q_des_arr = np.zeros((n_logs, 4))
    q_act_arr = np.zeros((n_logs, 4))
    tau_max = np.zeros(n_logs)
    min_ten = np.inf

    j = 0
    for step in range(n_steps):
        t = step * cfg.dt
        q_d, dq_d, ddq_d = eval_test_trajectory(t)
        u_cmd = controller_fn(q_d, dq_d, ddq_d)
        tensions, torques = _step_plant(model, data, act_pelvis, act_ten, L0, u_cmd, cfg, plant_cfg)
        min_ten = min(min_ten, float(np.min(tensions)))

        if step % stride == 0 and j < n_logs:
            q_m, _ = _read_segment_state(data, q_grp, d_grp)
            t_arr[j] = t
            q_des_arr[j] = q_d
            q_act_arr[j] = q_m
            tau_max[j] = float(np.max(torques))
            j += 1

    err_deg = np.rad2deg(q_act_arr - q_des_arr)
    mask_id = (t_arr >= 0.8) & (t_arr < 6.2)
    mask_ood = t_arr >= 6.8
    mask_all = t_arr >= 0.8

    return {
        "t": t_arr,
        "q_des": q_des_arr,
        "q_act": q_act_arr,
        "tau_max": tau_max,
        "min_tension": min_ten,
        "rmse_all_deg": float(np.sqrt(np.mean(err_deg[mask_all] ** 2))),
        "rmse_id_deg": float(np.sqrt(np.mean(err_deg[mask_id] ** 2))),
        "rmse_ood_deg": float(np.sqrt(np.mean(err_deg[mask_ood] ** 2))),
        "peak_tau_nm": float(np.max(tau_max[mask_all])),
    }


def run_residual_ablation(
    cfg: TailConfig = TailConfig(),
    plant_cfg: RealPlantConfig = RealPlantConfig(),
    export_png: bool = True,
) -> dict:
    """Ejecuta el estudio completo de ablación Sim-to-Real y guarda results/residual_ablation.png."""
    t0 = time.perf_counter()

    # 1. Calibración (16 s) sobre la planta real perturbada
    cal = collect_calibration_data(cfg, plant_cfg, duration=16.0)

    # 2. Entrenamiento en CPU (NumPy puro)
    t_fit0 = time.perf_counter()
    ml_pure = PureBlackBoxRFF(n_features=200, lengthscale=2.0, alpha=1e-2, seed=7)
    ml_pure.fit(cal["q"], cal["dq"], cal["ddq"], cal["u"])

    hybrid = HybridResidualModel(cfg, n_rff=120, lengthscale=2.2, alpha_phys=1e-2, alpha_rff=2.5, seed=13)
    hybrid.fit(cal["q"], cal["dq"], cal["ddq"], cal["u"])
    train_ms = (time.perf_counter() - t_fit0) * 1000.0

    # 3. Evaluación de los 3 controladores en la planta REAL (espuma + pelaje + fricción)
    res_nom_clean = _rollout_controller(cfg, None, lambda q, dq, ddq: nominal_kinematics(cfg, q))
    res_nom_real = _rollout_controller(cfg, plant_cfg, lambda q, dq, ddq: nominal_kinematics(cfg, q))
    res_ml_real = _rollout_controller(cfg, plant_cfg, ml_pure.predict)
    res_hyb_real = _rollout_controller(cfg, plant_cfg, hybrid.predict)
    elapsed = time.perf_counter() - t0

    if export_png:
        out_png = Path("results/residual_ablation.png")
        out_png.parent.mkdir(parents=True, exist_ok=True)
        t = res_nom_real["t"]

        fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.6), dpi=140, sharex=True)
        fig.suptitle(
            "Ablación Sim-to-Real v2.0 (Espuma + Pelaje + 12× Fricción): Nominal vs ML Puro vs Híbrido Residual",
            fontsize=11.0, fontweight="bold",
        )

        # Panel 1: Elevación proximal (Pitch) — donde domina la gravedad y el peso del pelaje
        ax = axes[0]
        ax.plot(t, np.rad2deg(res_nom_real["q_des"][:, 0]), color="#111827", lw=2.2, label="Objetivo deseado")
        ax.plot(t, np.rad2deg(res_nom_real["q_act"][:, 0]), color="#dc2626", lw=1.4, alpha=0.8,
                label=f"Nominal solo física (RMSE={res_nom_real['rmse_all_deg']:.1f}°)")
        ax.plot(t, np.rad2deg(res_ml_real["q_act"][:, 0]), color="#2563eb", lw=1.5, ls=":",
                label=f"ML Puro Caja Negra RFF (RMSE={res_ml_real['rmse_all_deg']:.1f}°)")
        ax.plot(t, np.rad2deg(res_hyb_real["q_act"][:, 0]), color="#d97706", lw=1.9, ls="--",
                label=f"Híbrido Física + Residuo (RMSE={res_hyb_real['rmse_all_deg']:.1f}°)")
        ax.axvspan(0.8, 6.2, color="#dcfce7", alpha=0.35, label="Acecho (In-Distribution)")
        ax.axvspan(6.8, 12.0, color="#fef3c7", alpha=0.45, label="Combate + Latigazo (OOD)")
        ax.set_ylabel("Pitch proximal θ_x1 [deg]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.8, ncol=2, loc="upper left")

        # Panel 2: Onda lateral distal (Yaw) — donde domina la fricción y el latigazo OOD
        ax = axes[1]
        ax.plot(t, np.rad2deg(res_nom_real["q_des"][:, 3]), color="#111827", lw=2.2, label="Objetivo deseado")
        ax.plot(t, np.rad2deg(res_nom_real["q_act"][:, 3]), color="#dc2626", lw=1.4, alpha=0.8, label="Nominal")
        ax.plot(t, np.rad2deg(res_ml_real["q_act"][:, 3]), color="#2563eb", lw=1.5, ls=":", label="ML Puro RFF")
        ax.plot(t, np.rad2deg(res_hyb_real["q_act"][:, 3]), color="#d97706", lw=1.9, ls="--", label="Híbrido Residual")
        ax.axvspan(0.8, 6.2, color="#dcfce7", alpha=0.35)
        ax.axvspan(6.8, 12.0, color="#fef3c7", alpha=0.45)
        ax.set_ylabel("Yaw distal θ_y2 [deg]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.0, loc="upper left")

        # Panel 3: Error angular instantáneo (norma RMS sobre los 4 ángulos)
        ax = axes[2]
        e_nom = np.sqrt(np.mean(np.rad2deg(res_nom_real["q_act"] - res_nom_real["q_des"]) ** 2, axis=1))
        e_ml = np.sqrt(np.mean(np.rad2deg(res_ml_real["q_act"] - res_ml_real["q_des"]) ** 2, axis=1))
        e_hyb = np.sqrt(np.mean(np.rad2deg(res_hyb_real["q_act"] - res_hyb_real["q_des"]) ** 2, axis=1))
        ax.plot(t, e_nom, color="#dc2626", lw=1.5, alpha=0.8, label="Error Nominal")
        ax.plot(t, e_ml, color="#2563eb", lw=1.5, ls=":", label="Error ML Puro RFF")
        ax.plot(t, e_hyb, color="#d97706", lw=1.9, label="Error Híbrido Residual")
        ax.axvspan(0.8, 6.2, color="#dcfce7", alpha=0.35)
        ax.axvspan(6.8, 12.0, color="#fef3c7", alpha=0.45)
        ax.set_xlabel("Tiempo [s]")
        ax.set_ylabel("Error RMS 4 ejes [deg]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, loc="upper left")

        plt.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)

    return {
        "elapsed_s": elapsed,
        "train_ms": train_ms,
        "hybrid_params": hybrid.n_params,
        "nom_clean_rmse": res_nom_clean["rmse_all_deg"],
        "nom_real_all": res_nom_real["rmse_all_deg"],
        "nom_real_id": res_nom_real["rmse_id_deg"],
        "nom_real_ood": res_nom_real["rmse_ood_deg"],
        "ml_real_all": res_ml_real["rmse_all_deg"],
        "ml_real_id": res_ml_real["rmse_id_deg"],
        "ml_real_ood": res_ml_real["rmse_ood_deg"],
        "hyb_real_all": res_hyb_real["rmse_all_deg"],
        "hyb_real_id": res_hyb_real["rmse_id_deg"],
        "hyb_real_ood": res_hyb_real["rmse_ood_deg"],
        "hyb_peak_tau": res_hyb_real["peak_tau_nm"],
        "hyb_min_tension": res_hyb_real["min_tension"],
    }


if __name__ == "__main__":
    s = run_residual_ablation()
    red_pct = (1.0 - s["hyb_real_all"] / max(s["nom_real_all"], 1e-6)) * 100.0
    ram_kb = (s["hybrid_params"] * 4) / 1024.0

    print("\n" + "=" * 78)
    print(f" ESTUDIO DE ABLACIÓN SIM-TO-REAL v2.0 (Entrenado en {s['train_ms']:.1f} ms | Total {s['elapsed_s']:.2f} s)")
    print("=" * 78)
    print(f" Tamaño modelo Híbrido (ESP32-S3)  : {s['hybrid_params']} floats ({ram_kb:.2f} KB RAM)")
    print(f" Brecha Sim-to-Real (Nominal)      : {s['nom_clean_rmse']:.2f}° (limpio) -> {s['nom_real_all']:.2f}° (con pelaje)")
    print("-" * 78)
    print(f" {'Controlador':<28} | {'In-Dist':>8} | {'OOD Whip':>8} | {'Total RMSE':>10}")
    print("-" * 78)
    print(f" {'1. Nominal (solo física)':<28} | {s['nom_real_id']:7.2f}° | {s['nom_real_ood']:7.2f}° | {s['nom_real_all']:9.2f}°")
    print(f" {'2. ML Puro Caja Negra (RFF)':<28} | {s['ml_real_id']:7.2f}° | {s['ml_real_ood']:7.2f}° | {s['ml_real_all']:9.2f}°")
    print(f" {'3. Híbrido Física + Residuo':<28} | {s['hyb_real_id']:7.2f}° | {s['hyb_real_ood']:7.2f}° | {s['hyb_real_all']:9.2f}°")
    print("-" * 78)
    print(f" Reducción de error vs Nominal     : -{red_pct:.1f}%")
    print(f" Torque pico Híbrido (vs 2.94 N·m) : {s['hyb_peak_tau']:.2f} N·m")
    print(" Gráfica guardada en: results/residual_ablation.png")
    print("=" * 78 + "\n")