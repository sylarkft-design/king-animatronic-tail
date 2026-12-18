"""Ejecutor principal de simulación MuJoCo (modo --headless rápido o --view interactivo)."""

import argparse
from pathlib import Path
import time
import numpy as np
import mujoco
import mujoco.viewer

from src.config import TailConfig
from src.cpg import HybridTailController
from src.mujoco_builder import build_king_tail_xml
from src.analyze import save_telemetry_csv, generate_summary_plot

TENDON_NAMES = (
    "t_p1_up", "t_p1_dn", "t_p1_left", "t_p1_right",
    "t_p2_up", "t_p2_dn", "t_p2_left", "t_p2_right",
)


def _setup_model(cfg: TailConfig):
    model = mujoco.MjModel.from_xml_string(build_king_tail_xml(cfg))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    act_pelvis = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        for n in ("act_px", "act_py", "act_pz", "act_pyaw")
    ]
    act_ten = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_" + n[2:])
        for n in TENDON_NAMES
    ]
    ten_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, n) for n in TENDON_NAMES]
    tip_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip_site")
    L0 = np.array([data.ten_length[tid] for tid in ten_ids])
    return model, data, act_pelvis, act_ten, tip_id, L0


def _apply_control_step(model, data, act_pelvis, act_ten, L0, ctrl_out, cfg: TailConfig):
    kp_act = np.array([24000, 24000, 19000, 19000, 7500, 7500, 6500, 6500], dtype=float)
    kd_act = np.array([460,   460,   380,   380,   160,  160,  140,  140],  dtype=float)
    b_virt = np.array([25,    25,    25,    25,    10,   10,   10,   10],   dtype=float)
    t0_pas = np.array([cfg.preload_passive_prox]*4 + [cfg.preload_passive_dist]*4, dtype=float)
    t0_act = np.array([cfg.preload_active_prox]*4 + [cfg.preload_active_dist]*4, dtype=float)

    for idx, aid in enumerate(act_pelvis):
        data.ctrl[aid] = ctrl_out.pelvis_cmd[idx]

    lam = ctrl_out.lam
    for idx, aid in enumerate(act_ten):
        kp = kp_act[idx] * lam
        kd = kd_act[idx] * lam + b_virt[idx] * (1.0 - lam)
        t0 = t0_act[idx] * lam + t0_pas[idx] * (1.0 - lam)
        model.actuator_gainprm[aid, 0] = kp
        model.actuator_biasprm[aid, 0] = -t0
        model.actuator_biasprm[aid, 1] = -kp
        model.actuator_biasprm[aid, 2] = -kd
        data.ctrl[aid] = L0[idx] + ctrl_out.dl_ref[idx]

    mujoco.mj_step(model, data)

    tensions = np.array([-data.actuator_force[aid] for aid in act_ten])
    net_pair = np.array([
        abs(tensions[0] - tensions[1]),
        abs(tensions[2] - tensions[3]),
        abs(tensions[4] - tensions[5]),
        abs(tensions[6] - tensions[7]),
    ])
    torques = (net_pair * cfg.pulley_r) / cfg.eta_mech
    return tensions, torques


def run_headless(cfg: TailConfig, duration: float = 20.0, log_stride: int = 5) -> dict:
    """Corre la física completa sin GUI (ideal para PCs livianas y pruebas automáticas)."""
    model, data, act_pelvis, act_ten, tip_id, L0 = _setup_model(cfg)
    ctrl = HybridTailController(cfg)
    n_steps = int(round(duration / cfg.dt))
    n_logs = (n_steps + log_stride - 1) // log_stride

    log = {
        "t": np.zeros(n_logs),
        "bpm": np.zeros(n_logs),
        "rmssd": np.zeros(n_logs),
        "imu": np.zeros(n_logs),
        "arousal": np.zeros(n_logs),
        "lam": np.zeros(n_logs),
        "tip_z": np.zeros(n_logs),
        "tensions": np.zeros((n_logs, 8)),
        "torques": np.zeros((n_logs, 4)),
        "cpg_xy": np.zeros((n_logs, 4)),
    }

    j = 0
    for step in range(n_steps):
        t_loop = (step * cfg.dt) % 20.0
        out = ctrl.step(t_loop, cfg.dt)
        tensions, torques = _apply_control_step(model, data, act_pelvis, act_ten, L0, out, cfg)

        if step % log_stride == 0 and j < n_logs:
            log["t"][j] = step * cfg.dt
            log["bpm"][j] = out.bpm
            log["rmssd"][j] = out.rmssd
            log["imu"][j] = out.imu_act
            log["arousal"][j] = out.arousal
            log["lam"][j] = out.lam
            log["tip_z"][j] = data.site_xpos[tip_id, 2]
            log["tensions"][j] = tensions
            log["torques"][j] = torques
            log["cpg_xy"][j] = out.cpg_xy
            j += 1

    return log


def run_viewer(cfg: TailConfig, substeps: int = 10) -> None:
    """Abre la ventana 3D interactiva de MuJoCo (substeps=10 -> 50 FPS liviano)."""
    model, data, act_pelvis, act_ten, tip_id, L0 = _setup_model(cfg)
    ctrl = HybridTailController(cfg)
    last_print = -1.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0.22, 0.0, 0.85]
        viewer.cam.distance = 2.15
        viewer.cam.azimuth = 132.0
        viewer.cam.elevation = -14.0

        while viewer.is_running():
            t_wall = time.perf_counter()
            for _ in range(substeps):
                t_loop = data.time % 20.0
                out = ctrl.step(t_loop, cfg.dt)
                tensions, torques = _apply_control_step(model, data, act_pelvis, act_ten, L0, out, cfg)
            viewer.sync()

            if data.time - last_print >= 0.6:
                last_print = data.time
                tip_cm = data.site_xpos[tip_id, 2] * 100.0
                print(
                    f"t={t_loop:5.2f}s | {out.phase_label:<26} | BPM={out.bpm:3.0f} "
                    f"HRV={out.rmssd:2.0f} | λ={out.lam:4.2f} | "
                    f"τ_prox={np.max(torques[:2]):4.2f}N·m | punta_Z={tip_cm:4.1f}cm"
                )

            sleep_dt = substeps * cfg.dt - (time.perf_counter() - t_wall)
            if sleep_dt > 0:
                time.sleep(sleep_dt)


def print_report(log: dict, cfg: TailConfig, elapsed_s: float) -> None:
    # Descarta los primeros 0.5 s de asentamiento inicial
    mask = log["t"] >= 0.5
    tau_p = log["torques"][mask, :2]
    tau_d = log["torques"][mask, 2:]
    ten_p = log["tensions"][mask, :4]
    ten_d = log["tensions"][mask, 4:]

    peak_p = float(np.max(tau_p))
    rms_p = float(np.sqrt(np.mean(tau_p**2)))
    peak_d = float(np.max(tau_d))
    sf_stall = cfg.servo_stall_torque_nm / max(peak_p, 1e-6)

    print("\n" + "=" * 74)
    print(f" REPORTE DE VALIDACIÓN — COLA KING (1.85 m | Simulado en {elapsed_s:.2f} s)")
    print("=" * 74)
    print(f" Margen anti-pandeo (k_tpu / |k_neg|) : {cfg.anti_buckling_margin():.2f}x  (OK > 1.0x)")
    print(f" Altura mínima de la punta al suelo   : {np.min(log['tip_z'][mask])*100:.1f} cm")
    print(f" Tensión pico Dyneema (prox / dist)   : {np.max(ten_p):.1f} N / {np.max(ten_d):.1f} N")
    print(f" Torque motor proximal (pico / RMS)   : {peak_p:.2f} / {rms_p:.2f} N·m "
          f"({peak_p*10.2:.1f} kg·cm pico)")
    print(f" Torque motor distal   (pico)         : {peak_d:.2f} N·m ({peak_d*10.2:.1f} kg·cm)")
    print(f" Factor seguridad STS3215 (vs 30kgcm) : {sf_stall:.2f}x  "
          f"(RMS vs continuo 0.98 N·m: {'OK' if rms_p < cfg.servo_cont_torque_nm else 'ALTO'})")
    print("=" * 74 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Simulador MuJoCo — Cola Animatrónica King")
    parser.add_argument("--view", action="store_true", help="Abre la ventana 3D interactiva")
    parser.add_argument("--duration", type=float, default=20.0, help="Duración headless [s]")
    parser.add_argument("--no-export", action="store_true", help="No guardar CSV ni PNG")
    args = parser.parse_args()

    cfg = TailConfig()
    if args.view:
        run_viewer(cfg)
    else:
        t0 = time.perf_counter()
        log = run_headless(cfg, duration=args.duration)
        elapsed = time.perf_counter() - t0
        print_report(log, cfg, elapsed)
        if not args.no_export:
            out_dir = Path("results")
            save_telemetry_csv(log, out_dir / "telemetry.csv")
            generate_summary_plot(log, cfg, out_dir / "summary_report.png")
            print(" Archivos generados: results/telemetry.csv y results/summary_report.png\n")


if __name__ == "__main__":
    main()