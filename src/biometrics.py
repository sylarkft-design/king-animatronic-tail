"""Procesamiento de bioseñales reales (ECG R-R + IMU) y filtro Bayesiano HMM (4 Hz).

Resuelve artefactos de movimiento, latidos perdidos por BLE y rebotes de estado
(chattering) antes de alimentar los pesos emocionales al CPG de Hopf.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.cpg import STATE_NAMES, compute_biometric_state


@dataclass(frozen=True)
class BioSensorConfig:
    """Parámetros realistas de ruido y artefactos en banda pectoral BLE + IMU."""
    rr_min_ms: float = 340.0          # Límite fisiológico superior (~176 BPM)
    rr_max_ms: float = 1400.0         # Límite fisiológico inferior (~43 BPM)
    max_rel_jump: float = 0.20        # Regla de Malik: rechaza saltos > 20% respecto a mediana local
    artifact_rate_rest: float = 0.05  # 5% de artefactos en reposo/alerta
    artifact_rate_walk: float = 0.10  # 10% de artefactos al caminar (movimiento de electrodos)
    imu_noise_std: float = 0.12       # Ruido de actividad IMU
    imu_spike_prob: float = 0.03      # Golpes/sacudidas breves en el sensor


class RRFeatureExtractor:
    """Filtro online de artefactos R-R y extracción limpia de BPM, RMSSD e IMU."""

    def __init__(self, cfg: BioSensorConfig = BioSensorConfig(), bpm_win: int = 8, hrv_win: int = 12):
        self.cfg = cfg
        self.raw_recent: deque[float] = deque(maxlen=5)
        self.valid_rr: deque[float] = deque(maxlen=bpm_win)
        self.valid_diffs: deque[float] = deque(maxlen=hrv_win)
        self._prev_valid_rr: float | None = None
        self._imu_ema: float = 0.05
        self.n_total: int = 0
        self.n_rejected: int = 0

    def push_rr(self, rr_ms: float) -> bool:
        """Procesa un nuevo intervalo R-R [ms]. Retorna True si el latido es fisiológicamente válido."""
        self.n_total += 1

        # 1. Compuerta fisiológica dura (elimina dobles disparos y latidos perdidos)
        if not (self.cfg.rr_min_ms <= rr_ms <= self.cfg.rr_max_ms):
            self.n_rejected += 1
            self._prev_valid_rr = None
            return False

        # 2. Filtro de mediana móvil sobre los últimos 5 latidos dentro de rango
        #    Rechaza picos aislados pero permite transiciones reales de ritmo sin bloquearse.
        is_valid = True
        if len(self.raw_recent) >= 3:
            med_rr = float(np.median(self.raw_recent))
            if abs(rr_ms - med_rr) / med_rr > self.cfg.max_rel_jump:
                is_valid = False

        self.raw_recent.append(rr_ms)

        if not is_valid:
            self.n_rejected += 1
            self._prev_valid_rr = None
            return False

        # 3. Solo calcula diferencias sucesivas entre pares consecutivos válidos
        if self._prev_valid_rr is not None:
            self.valid_diffs.append(rr_ms - self._prev_valid_rr)
        self._prev_valid_rr = rr_ms
        self.valid_rr.append(rr_ms)
        return True

    def update_imu(self, imu_meas: float, alpha: float = 0.35) -> float:
        """Suavizado exponencial rápido para rechazar sacudidas aisladas de la IMU."""
        imu_clamped = float(np.clip(imu_meas, 0.0, 1.0))
        self._imu_ema += alpha * (imu_clamped - self._imu_ema)
        return self._imu_ema

    def get_features(self) -> tuple[float, float, float]:
        """Retorna (bpm, rmssd_ms, imu_act_smooth)."""
        bpm = 60000.0 / float(np.mean(self.valid_rr)) if self.valid_rr else 70.0
        if len(self.valid_diffs) >= 2:
            diffs = np.asarray(self.valid_diffs, dtype=float)
            rmssd = float(np.sqrt(np.mean(diffs ** 2)))
        else:
            rmssd = 65.0
        return bpm, rmssd, self._imu_ema


class BiometricHMMFilter:
    """Filtro Forward Bayesiano de 4 estados latentes (compatible con STATE_PARAMS de cpg.py)."""

    def __init__(self, stay_prob: float = 0.96):
        self.n_states = 4
        off_diag = (1.0 - stay_prob) / (self.n_states - 1)
        self.A = np.full((self.n_states, self.n_states), off_diag, dtype=float)
        np.fill_diagonal(self.A, stay_prob)

        # Emisiones gaussianas [BPM, RMSSD_ms, IMU_act] por estado:
        # 0: Reposo, 1: Caminata, 2: Acecho/Alerta, 3: Combate King
        self.means = np.array([
            [68.0,  72.0, 0.05],
            [94.0,  52.0, 0.80],
            [108.0, 32.0, 0.08],
            [136.0, 18.0, 0.14],
        ], dtype=float)
        self.stds = np.array([
            [11.0, 18.0, 0.16],
            [14.0, 18.0, 0.22],
            [12.0, 14.0, 0.16],
            [14.0, 12.0, 0.22],
        ], dtype=float)
        self.reset()

    def reset(self) -> None:
        self.posterior = np.array([0.85, 0.05, 0.05, 0.05], dtype=float)

    def _log_emission(self, obs: np.ndarray) -> np.ndarray:
        z = (obs - self.means) / self.stds
        return -0.5 * np.sum(z ** 2 + 2.0 * np.log(self.stds), axis=1)

    def update(self, bpm: float, rmssd: float, imu_act: float) -> np.ndarray:
        """Ejecuta predicción + actualización bayesiana y retorna pesos posteriores [4]."""
        obs = np.array([bpm, rmssd, imu_act], dtype=float)
        prior = self.posterior @ self.A
        log_lik = self._log_emission(obs)
        log_lik -= float(np.max(log_lik))  # Estabilidad numérica
        unnorm = prior * np.exp(log_lik) + 1e-12
        self.posterior = unnorm / float(np.sum(unnorm))
        return self.posterior.copy()


def _ground_truth_profile(t: float) -> tuple[int, float, float, float]:
    """Escenario realista de 60 s: Reposo -> Caminata -> Acecho -> Combate King."""
    knots = np.array([0.0, 14.2, 15.8, 29.2, 30.8, 44.2, 45.8, 60.0])
    bpm_k = np.array([68.,  68.,  96.,  96., 108., 108., 138., 138.])
    hrv_k = np.array([72.,  72.,  52.,  52.,  30.,  30.,  18.,  18.])
    imu_k = np.array([.05,  .05,  .80,  .80,  .08,  .08,  .14,  .14])

    bpm = float(np.interp(t, knots, bpm_k))
    rmssd = float(np.interp(t, knots, hrv_k))
    imu = float(np.interp(t, knots, imu_k))
    if t < 15.0:
        state = 0
    elif t < 30.0:
        state = 1
    elif t < 45.0:
        state = 2
    else:
        state = 3
    return state, bpm, rmssd, imu


def generate_noisy_rr_stream(
    duration: float = 60.0,
    cfg: BioSensorConfig = BioSensorConfig(),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Genera tiempos de latido, R-R crudos contaminados con artefactos y máscara de artefactos."""
    rng = np.random.default_rng(seed)
    t_beats, rr_raw, is_artifact = [], [], []
    t = 0.0

    while t < duration:
        _, bpm, rmssd, imu = _ground_truth_profile(t)
        rr_mean = 60000.0 / bpm
        # Variabilidad fisiológica: E[(RR_k - RR_{k-1})^2] = 2*sigma^2 = RMSSD^2
        sigma_rr = rmssd / np.sqrt(2.0)
        rr_clean = float(np.clip(rr_mean + rng.normal(0.0, sigma_rr), 370.0, 1250.0))

        p_art = cfg.artifact_rate_walk if imu > 0.5 else cfg.artifact_rate_rest
        if rng.random() < p_art:
            kind = int(rng.integers(0, 3))
            if kind == 0:
                rr_meas = float(rng.uniform(280.0, 330.0))   # Doble disparo por golpe
            elif kind == 1:
                rr_meas = float(rr_clean * rng.uniform(1.75, 2.05))  # Latido perdido BLE
            else:
                rr_meas = float(rr_clean * rng.choice([0.62, 1.42]))  # Ectópico / contacto flojo
            art = True
        else:
            rr_meas = rr_clean
            art = False

        t += rr_clean / 1000.0
        if t <= duration:
            t_beats.append(t)
            rr_raw.append(rr_meas)
            is_artifact.append(art)

    return np.asarray(t_beats), np.asarray(rr_raw), np.asarray(is_artifact, dtype=bool)


def run_biometric_benchmark(
    duration: float = 60.0,
    seed: int = 42,
    export_png: bool = True,
) -> dict:
    """Compara la heurística estática cruda (v1.0) vs Filtro de Artefactos + HMM (v1.1)."""
    t0 = time.perf_counter()
    cfg = BioSensorConfig()
    rng = np.random.default_rng(seed + 100)

    t_beats, rr_raw, is_art = generate_noisy_rr_stream(duration=duration, cfg=cfg, seed=seed)
    extractor = RRFeatureExtractor(cfg)
    hmm = BiometricHMMFilter(stay_prob=0.96)

    dt = 0.25  # Lazo de telemetría a 4 Hz (misma cadencia que ESP32-S3)
    t_grid = np.arange(0.0, duration, dt)
    n_steps = len(t_grid)

    true_states = np.zeros(n_steps, dtype=int)
    raw_preds = np.zeros(n_steps, dtype=int)
    hmm_preds = np.zeros(n_steps, dtype=int)
    posteriors = np.zeros((n_steps, 4), dtype=float)
    raw_win: deque[float] = deque(maxlen=10)
    accepted_mask = np.zeros(len(t_beats), dtype=bool)

    b_idx = 0
    for k, tk in enumerate(t_grid):
        st_true, _, _, imu_true = _ground_truth_profile(tk)
        true_states[k] = st_true

        # Ingesta todos los latidos recibidos por BLE en este intervalo de 0.25 s
        while b_idx < len(t_beats) and t_beats[b_idx] <= tk:
            raw_win.append(float(rr_raw[b_idx]))
            accepted_mask[b_idx] = extractor.push_rr(float(rr_raw[b_idx]))
            b_idx += 1

        # Lectura ruidosa de IMU (con sacudidas ocasionales)
        imu_meas = imu_true + float(rng.normal(0.0, cfg.imu_noise_std))
        if rng.random() < cfg.imu_spike_prob:
            imu_meas = float(rng.uniform(0.0, 0.95))
        imu_meas = float(np.clip(imu_meas, 0.0, 1.0))

        # 1. Baseline crudo (v1.0 sin rechazo de artefactos ni HMM)
        if len(raw_win) >= 3:
            arr_raw = np.asarray(raw_win, dtype=float)
            bpm_raw = 60000.0 / float(np.mean(arr_raw))
            rmssd_raw = float(np.sqrt(np.mean(np.diff(arr_raw) ** 2)))
        else:
            bpm_raw, rmssd_raw = 70.0, 70.0
        _, w_raw = compute_biometric_state(bpm_raw, rmssd_raw, imu_meas)
        raw_preds[k] = int(np.argmax(w_raw))

        # 2. Pipeline v1.1 (Rechazo de artefactos + EMA IMU + Filtro Bayesiano HMM)
        extractor.update_imu(imu_meas)
        bpm_c, rmssd_c, imu_c = extractor.get_features()
        post = hmm.update(bpm_c, rmssd_c, imu_c)
        posteriors[k] = post
        hmm_preds[k] = int(np.argmax(post))

    elapsed = time.perf_counter() - t0
    acc_raw = float(np.mean(raw_preds == true_states))
    acc_hmm = float(np.mean(hmm_preds == true_states))
    switches_raw = int(np.sum(np.diff(raw_preds) != 0))
    switches_hmm = int(np.sum(np.diff(hmm_preds) != 0))
    calm_mask = t_grid < 30.0
    false_combat_raw = int(np.sum(raw_preds[calm_mask] == 3))
    false_combat_hmm = int(np.sum(hmm_preds[calm_mask] == 3))

    if export_png:
        out_png = Path("results/biometrics_validation.png")
        out_png.parent.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.2), dpi=140, sharex=True)
        fig.suptitle(
            "Validación Biométrica v1.1: Rechazo de Artefactos R-R + Filtro Bayesiano HMM (4 Hz)",
            fontsize=11.5, fontweight="bold",
        )

        # Panel 1: Intervalos R-R crudos vs aceptados
        ax = axes[0]
        ax.plot(t_beats[accepted_mask], rr_raw[accepted_mask], color="#2563eb", lw=1.4,
                label=f"Latidos válidos aceptados ({int(np.sum(accepted_mask))})")
        rej = ~accepted_mask
        ax.scatter(t_beats[rej], rr_raw[rej], color="#dc2626", marker="x", s=38, zorder=5,
                   label=f"Artefactos rechazados ({int(np.sum(rej))})")
        ax.set_ylabel("Intervalo R-R [ms]")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, loc="upper right")

        # Panel 2: Comparativa de clasificación (Crudo v1.0 vs HMM v1.1)
        ax = axes[1]
        ax.step(t_grid, true_states, where="post", color="#111827", lw=2.3, label="Estado real")
        ax.step(t_grid, raw_preds, where="post", color="#dc2626", lw=1.1, alpha=0.65,
                label=f"Heurística cruda v1.0 (Acc={acc_raw*100:.1f}%, saltos={switches_raw})")
        ax.step(t_grid, hmm_preds, where="post", color="#d97706", lw=1.9, ls="--",
                label=f"Filtro HMM v1.1 (Acc={acc_hmm*100:.1f}%, saltos={switches_hmm})")
        ax.set_yticks([0, 1, 2, 3])
        ax.set_yticklabels(["Reposo", "Caminata", "Acecho", "Combate"])
        ax.set_ylabel("Estado estimado")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, loc="upper left")

        # Panel 3: Probabilidades posteriores P(s_t | o_{1:t}) -> directo al CPG
        ax = axes[2]
        colors = ("#64748b", "#16a34a", "#f59e0b", "#dc2626")
        for s_idx, (name, col) in enumerate(zip(STATE_NAMES, colors)):
            ax.plot(t_grid, posteriors[:, s_idx], color=col, lw=1.6, label=name)
        ax.set_xlabel("Tiempo [s]")
        ax.set_ylabel("Probabilidad posterior")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.2, ncol=4, loc="upper center")

        plt.tight_layout()
        fig.savefig(out_png)
        plt.close(fig)

    return {
        "elapsed_s": elapsed,
        "n_beats": int(len(t_beats)),
        "n_artifacts_true": int(np.sum(is_art)),
        "n_rejected": extractor.n_rejected,
        "acc_raw": acc_raw,
        "acc_hmm": acc_hmm,
        "switches_raw": switches_raw,
        "switches_hmm": switches_hmm,
        "false_combat_raw": false_combat_raw,
        "false_combat_hmm": false_combat_hmm,
    }


if __name__ == "__main__":
    stats = run_biometric_benchmark()
    print("\n" + "=" * 74)
    print(f" BENCHMARK BIOMÉTRICO HMM (60 s simulados en {stats['elapsed_s']:.2f} s)")
    print("=" * 74)
    print(f" Latidos totales / artefactos reales  : {stats['n_beats']} / {stats['n_artifacts_true']} "
          f"(rechazados: {stats['n_rejected']})")
    print(f" Precisión estado (Crudo v1.0 vs HMM) : {stats['acc_raw']*100:.1f}% -> {stats['acc_hmm']*100:.1f}%")
    print(f" Cambios de estado (Ideal = 3)        : {stats['switches_raw']} (Crudo) -> {stats['switches_hmm']} (HMM)")
    print(f" Falsos Combates en Reposo/Caminata   : {stats['false_combat_raw']} (Crudo) -> {stats['false_combat_hmm']} (HMM)")
    print(" Gráfica guardada en: results/biometrics_validation.png")
    print("=" * 74 + "\n")