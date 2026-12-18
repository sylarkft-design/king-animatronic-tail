"""Exporta telemetría CSV y genera gráficas de validación sin abrir ventanas pesadas."""

import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.config import TailConfig


def save_telemetry_csv(log: dict, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "t", "bpm", "rmssd", "imu_act", "arousal", "lambda", "tip_z_cm",
        "t_prox_max_N", "t_dist_max_N", "tau_prox_max_Nm", "tau_dist_max_Nm",
        "cpg_x1", "cpg_y1", "cpg_x2", "cpg_y2",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(len(log["t"])):
            writer.writerow([
                f"{log['t'][i]:.4f}", f"{log['bpm'][i]:.2f}", f"{log['rmssd'][i]:.2f}",
                f"{log['imu'][i]:.3f}", f"{log['arousal'][i]:.4f}", f"{log['lam'][i]:.4f}",
                f"{log['tip_z'][i]*100:.2f}",
                f"{np.max(log['tensions'][i, :4]):.2f}", f"{np.max(log['tensions'][i, 4:]):.2f}",
                f"{np.max(log['torques'][i, :2]):.4f}", f"{np.max(log['torques'][i, 2:]):.4f}",
                f"{log['cpg_xy'][i, 0]:.4f}", f"{log['cpg_xy'][i, 1]:.4f}",
                f"{log['cpg_xy'][i, 2]:.4f}", f"{log['cpg_xy'][i, 3]:.4f}",
            ])


def generate_summary_plot(log: dict, cfg: TailConfig, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    t = log["t"]
    tau_prox = np.max(log["torques"][:, :2], axis=1)
    tau_dist = np.max(log["torques"][:, 2:], axis=1)
    ten_prox = np.max(log["tensions"][:, :4], axis=1)
    ten_dist = np.max(log["tensions"][:, 4:], axis=1)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=140)
    fig.suptitle(
        f"Cola Animatrónica King (1.85 m | 24 vértebras | Caja directa {cfg.enclosure_depth_mm:.0f} mm)",
        fontsize=12, fontweight="bold",
    )

    # 1. Bioseñales y autoridad de impedancia lambda(t)
    ax = axes[0, 0]
    ax.plot(t, log["arousal"], color="#dc2626", lw=1.6, label="Arousal (BPM+HRV-IMU)")
    ax.plot(t, log["lam"], color="#111827", lw=2.0, label="Autoridad λ(t)")
    ax.plot(t, log["imu"], color="#16a34a", lw=1.3, ls="--", label="Actividad IMU")
    ax.set_title("Fusión Biométrica -> Autoridad Física λ(t)")
    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel("Nivel normalizado [0 - 1]")
    ax.set_ylim(-0.05, 1.12)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Torques vs límites reales del Feetech STS3215
    ax = axes[0, 1]
    ax.plot(t, tau_prox, color="#d97706", lw=1.8, label="Motor Proximal (pico par)")
    ax.plot(t, tau_dist, color="#2563eb", lw=1.5, ls="--", label="Motor Distal (pico par)")
    ax.axhline(cfg.servo_cont_torque_nm, color="#059669", ls=":", lw=1.6,
               label=f"Límite continuo STS3215 ({cfg.servo_cont_torque_nm:.2f} N·m)")
    ax.set_title("Torque Neto en Poleas (12 mm | Eficiencia PTFE 85 %)")
    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel("Torque [N·m]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. Tensiones en Dyneema y altura libre al suelo
    ax = axes[1, 0]
    ax.plot(t, ten_prox, color="#b91c1c", lw=1.6, label="Tensión Proximal [N]")
    ax.plot(t, ten_dist, color="#7c3aed", lw=1.4, ls="--", label="Tensión Distal [N]")
    ax.set_title("Tensiones en Tendones y Altura Libre de la Punta")
    ax.set_xlabel("Tiempo [s]")
    ax.set_ylabel("Tensión [N]", color="#b91c1c")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(t, log["tip_z"] * 100.0, color="#0284c7", lw=1.5, alpha=0.85, label="Altura punta [cm]")
    ax2.set_ylabel("Altura punta al suelo [cm]", color="#0284c7")
    lines1, lbl1 = ax.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbl1 + lbl2, fontsize=8, loc="upper left")

    # 4. Retrato de fase del CPG de Hopf
    ax = axes[1, 1]
    xy = log["cpg_xy"]
    ax.plot(xy[:, 0], xy[:, 1], color="#d97706", lw=1.4, label="Oscilador 1 (Proximal)")
    ax.plot(xy[:, 2], xy[:, 3], color="#1f2937", lw=1.2, alpha=0.85, label="Oscilador 2 (Distal)")
    ax.set_title("Retrato de Fase CPG (Ciclos Límite de Hopf)")
    ax.set_xlabel("x (curvatura lateral)")
    ax.set_ylabel("y (cuadratura)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)