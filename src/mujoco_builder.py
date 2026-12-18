"""Generador procedural del modelo MJCF de MuJoCo a partir de TailConfig."""

import numpy as np
from src.config import TailConfig


def build_king_tail_xml(cfg: TailConfig) -> str:
    n_prox, n_dist, n_tot = cfg.n_prox, cfg.n_dist, cfg.n_total
    h1, h2 = cfg.h_prox, cfg.h_dist
    d1_arr, d2_arr = cfg.d1_arr, cfg.d2_arr
    masses = cfg.masses
    stiff_p, stiff_d = cfg.stiff_prox, cfg.stiff_dist
    damp_p, damp_d = cfg.damp_prox, cfg.damp_dist
    radii = np.linspace(0.044, 0.023, n_tot)
    m_frac = cfg.guide_margin_frac

    body_tags = []
    for i in range(n_tot):
        is_prox = i < n_prox
        h = h1 if is_prox else h2
        m = masses[i]
        r_vis = radii[i]
        x_off = 0.020 if i == 0 else (h1 if (i - 1) < n_prox else h2)

        is_pitch = (i % 2 == 0)
        axis = "0 1 0" if is_pitch else "0 0 1"
        if is_prox:
            j_range = "-15 12" if is_pitch else "-14 14"
            stiff, damp, fric = stiff_p[i], damp_p[i], 0.002
        else:
            j_range = "-18 18"
            k_d = i - n_prox
            stiff, damp, fric = stiff_d[k_d], damp_d[k_d], 0.001

        ix = max(0.5 * m * r_vis**2, 1e-6)
        iyz = max(m * (3 * r_vis**2 + h**2) / 12.0, 1e-6)
        mat = "mat_black" if i >= n_tot - 4 else ("mat_spot" if i % 3 == 1 else "mat_gold")

        indent = "  " * (i + 3)
        lines = [
            f'{indent}<body name="v_{i}" pos="{x_off:.4f} 0 0">',
            f'{indent}  <inertial pos="{h/2:.4f} 0 0" mass="{m:.5f}" '
            f'diaginertia="{ix:.6e} {iyz:.6e} {iyz:.6e}"/>',
            f'{indent}  <joint name="j_{i}" type="hinge" pos="0 0 0" axis="{axis}" '
            f'limited="true" range="{j_range}" damping="{damp:.4f}" stiffness="{stiff:.4f}" frictionloss="{fric}"/>',
            f'{indent}  <geom name="g_{i}" type="capsule" fromto="0.002 0 0 {h-0.002:.4f} 0 0" '
            f'size="{r_vis:.4f}" material="{mat}" contype="2" conaffinity="1"/>',
        ]

        x_in, x_out = m_frac * h, (1.0 - m_frac) * h
        if is_prox:
            r1 = d1_arr[i]
            if i == n_prox - 2:
                r2 = 0.0075
            elif i == n_prox - 1:
                r2 = 0.0115
            else:
                r2 = cfg.d12_base

            for tag, xp in (("in", x_in), ("out", x_out)):
                lines += [
                    f'{indent}  <site name="s_p1_up_{tag}_{i}" pos="{xp:.4f} 0 {r1:.4f}" size="0.0018"/>',
                    f'{indent}  <site name="s_p1_dn_{tag}_{i}" pos="{xp:.4f} 0 {-r1:.4f}" size="0.0018"/>',
                    f'{indent}  <site name="s_p1_l_{tag}_{i}"  pos="{xp:.4f} {r1:.4f} 0" size="0.0018"/>',
                    f'{indent}  <site name="s_p1_r_{tag}_{i}"  pos="{xp:.4f} {-r1:.4f} 0" size="0.0018"/>',
                    f'{indent}  <site name="s_p2_up_{tag}_{i}" pos="{xp:.4f} 0 {r2:.4f}" size="0.0014"/>',
                    f'{indent}  <site name="s_p2_dn_{tag}_{i}" pos="{xp:.4f} 0 {-r2:.4f}" size="0.0014"/>',
                    f'{indent}  <site name="s_p2_l_{tag}_{i}"  pos="{xp:.4f} {r2:.4f} 0" size="0.0014"/>',
                    f'{indent}  <site name="s_p2_r_{tag}_{i}"  pos="{xp:.4f} {-r2:.4f} 0" size="0.0014"/>',
                ]
        else:
            r2 = d2_arr[i - n_prox]
            for tag, xp in (("in", x_in), ("out", x_out)):
                lines += [
                    f'{indent}  <site name="s_p2_up_{tag}_{i}" pos="{xp:.4f} 0 {r2:.4f}" size="0.0018"/>',
                    f'{indent}  <site name="s_p2_dn_{tag}_{i}" pos="{xp:.4f} 0 {-r2:.4f}" size="0.0018"/>',
                    f'{indent}  <site name="s_p2_l_{tag}_{i}"  pos="{xp:.4f} {r2:.4f} 0" size="0.0018"/>',
                    f'{indent}  <site name="s_p2_r_{tag}_{i}"  pos="{xp:.4f} {-r2:.4f} 0" size="0.0018"/>',
                ]
            if i == n_tot - 1:
                lines.append(f'{indent}  <site name="tip_site" pos="{h:.4f} 0 0" size="0.004" rgba="1 0 0 1"/>')

        body_tags.append("\n".join(lines))

    vertebra_chain = "\n".join(body_tags) + "\n" + "\n".join(
        "  " * (i + 3) + "</body>" for i in reversed(range(n_tot))
    )

    def tendon_xml(name: str, prefix: str, count: int, rgba: str) -> str:
        sites = [f'      <site site="s_{prefix}_b"/>']
        for k in range(count):
            sites.append(f'      <site site="s_{prefix}_in_{k}"/>')
            sites.append(f'      <site site="s_{prefix}_out_{k}"/>')
        return f'    <spatial name="{name}" width="0.0022" rgba="{rgba}">\n' + "\n".join(sites) + "\n    </spatial>"

    tendons_block = "\n".join([
        tendon_xml("t_p1_up",    "p1_up", n_prox, "0.95 0.25 0.15 0.90"),
        tendon_xml("t_p1_dn",    "p1_dn", n_prox, "0.95 0.55 0.15 0.80"),
        tendon_xml("t_p1_left",  "p1_l",  n_prox, "0.15 0.75 0.95 0.80"),
        tendon_xml("t_p1_right", "p1_r",  n_prox, "0.15 0.45 0.95 0.80"),
        tendon_xml("t_p2_up",    "p2_up", n_tot,  "0.95 0.15 0.75 0.85"),
        tendon_xml("t_p2_dn",    "p2_dn", n_tot,  "0.70 0.20 0.85 0.75"),
        tendon_xml("t_p2_left",  "p2_l",  n_tot,  "0.20 0.95 0.45 0.80"),
        tendon_xml("t_p2_right", "p2_r",  n_tot,  "0.15 0.70 0.35 0.80"),
    ])

    half_box_x = (cfg.enclosure_depth_mm / 1000.0) / 2.0
    d1_0, d12_0 = d1_arr[0], cfg.d12_base

    return f"""<mujoco model="king_tail_185cm">
  <compiler angle="degree" coordinate="local" inertiafromgeom="false"/>
  <option timestep="{cfg.dt}" gravity="0 0 -9.81" integrator="implicitfast"/>

  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.35 0.35 0.35" specular="0.2 0.2 0.2"/>
  </visual>

  <asset>
    <texture name="tex_floor" type="2d" builtin="checker" rgb1="0.22 0.24 0.28" rgb2="0.16 0.18 0.21"
             width="512" height="512" mark="edge" markrgb="0.32 0.35 0.40"/>
    <material name="mat_floor" texture="tex_floor" texrepeat="6 6" reflectance="0.15"/>
    <material name="mat_gold"  rgba="0.88 0.62 0.16 1.0" specular="0.15" shininess="0.2"/>
    <material name="mat_spot"  rgba="0.32 0.22 0.08 1.0" specular="0.10" shininess="0.15"/>
    <material name="mat_black" rgba="0.11 0.11 0.13 1.0" specular="0.15" shininess="0.2"/>
    <material name="mat_body"  rgba="0.35 0.42 0.52 0.32" specular="0.1" shininess="0.1"/>
    <material name="mat_pack"  rgba="0.18 0.20 0.24 0.95" specular="0.4" shininess="0.5"/>
  </asset>

  <worldbody>
    <light pos="1.8 -1.8 2.8" dir="-0.5 0.5 -1" diffuse="0.85 0.85 0.85"/>
    <light pos="-1.5 1.5 2.0" dir="0.5 -0.5 -1" diffuse="0.40 0.40 0.45"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="mat_floor" contype="1" conaffinity="2"/>

    <body name="pelvis" pos="0 0 {cfg.sacrum_height:.3f}">
      <inertial pos="0 0 0" mass="10.0" diaginertia="0.4 0.4 0.4"/>
      <joint name="pelvis_x"   type="slide" axis="1 0 0" damping="20"/>
      <joint name="pelvis_y"   type="slide" axis="0 1 0" damping="20"/>
      <joint name="pelvis_z"   type="slide" axis="0 0 1" damping="20"/>
      <joint name="pelvis_yaw" type="hinge" axis="0 0 1" damping="5"/>

      <geom type="capsule" fromto="0 -0.11 0 0 0.11 0" size="0.105" material="mat_body" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 0 0.08 0 0 0.56" size="0.145" material="mat_body" contype="0" conaffinity="0"/>
      <geom type="sphere"  pos="0 0 0.78" size="0.115" material="mat_body" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="-0.08 0 0.78 -0.19 0 0.78" size="0.025" rgba="0.9 0.7 0.2 0.7" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0  0.11 -0.05 0  0.11 -0.90" size="0.068" material="mat_body" contype="0" conaffinity="0"/>
      <geom type="capsule" fromto="0 -0.11 -0.05 0 -0.11 -0.90" size="0.068" material="mat_body" contype="0" conaffinity="0"/>

      <!-- Caja lumbar directa (68 mm de fondo) -->
      <geom type="box" pos="{0.085 + half_box_x:.4f} 0 0.02" size="{half_box_x:.4f} 0.095 0.065"
            material="mat_pack" contype="0" conaffinity="0"/>

      <body name="tail_base" pos="{0.09 + 2*half_box_x:.4f} 0 -0.01" euler="0 {cfg.mount_pitch_deg:.1f} 0">
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
        <geom type="cylinder" fromto="0 0 0 0.020 0 0" size="0.044" material="mat_pack" contype="0" conaffinity="0"/>
        <site name="s_p1_up_b" pos="0.016 0 {d1_0:.4f}" size="0.0018"/>
        <site name="s_p1_dn_b" pos="0.016 0 {-d1_0:.4f}" size="0.0018"/>
        <site name="s_p1_l_b"  pos="0.016 {d1_0:.4f} 0" size="0.0018"/>
        <site name="s_p1_r_b"  pos="0.016 {-d1_0:.4f} 0" size="0.0018"/>
        <site name="s_p2_up_b" pos="0.016 0 {d12_0:.4f}" size="0.0014"/>
        <site name="s_p2_dn_b" pos="0.016 0 {-d12_0:.4f}" size="0.0014"/>
        <site name="s_p2_l_b"  pos="0.016 {d12_0:.4f} 0" size="0.0014"/>
        <site name="s_p2_r_b"  pos="0.016 {-d12_0:.4f} 0" size="0.0014"/>

{vertebra_chain}
      </body>
    </body>
  </worldbody>

  <tendon>
{tendons_block}
  </tendon>

  <actuator>
    <general name="act_px"   joint="pelvis_x"   gaintype="fixed" biastype="affine" gainprm="4000" biasprm="0 -4000 -400"/>
    <general name="act_py"   joint="pelvis_y"   gaintype="fixed" biastype="affine" gainprm="4000" biasprm="0 -4000 -400"/>
    <general name="act_pz"   joint="pelvis_z"   gaintype="fixed" biastype="affine" gainprm="4000" biasprm="0 -4000 -400"/>
    <general name="act_pyaw" joint="pelvis_yaw" gaintype="fixed" biastype="affine" gainprm="800"  biasprm="0 -800 -55"/>

    <general name="act_p1_up"    tendon="t_p1_up"    gaintype="fixed" biastype="affine" gainprm="0" biasprm="-{cfg.preload_passive_prox} 0 -25" forcelimited="true" forcerange="-180 0"/>
    <general name="act_p1_dn"    tendon="t_p1_dn"    gaintype="fixed" biastype="affine" gainprm="0" biasprm="-{cfg.preload_passive_prox} 0 -25" forcelimited="true" forcerange="-180 0"/>
    <general name="act_p1_left"  tendon="t_p1_left"  gaintype="fixed" biastype="affine" gainprm="0" biasprm="-{cfg.preload_passive_prox} 0 -25" forcelimited="true" forcerange="-180 0"/>
    <general name="act_p1_right" tendon="t_p1_right" gaintype="fixed" biastype="affine" gainprm="0" biasprm="-{cfg.preload_passive_prox} 0 -25" forcelimited="true" forcerange="-180 0"/>
    <general name="act_p2_up"    tendon="t_p2_up"    gaintype="fixed" biastype="affine" gainprm="0" biasprm="-{cfg.preload_passive_dist} 0 -10" forcelimited="true" forcerange="-120 0"/>
    <general name="act_p2_dn"    tendon="t_p2_dn"    gaintype="fixed" biastype="affine" gainprm="0" biasprm="-{cfg.preload_passive_dist} 0 -10" forcelimited="true" forcerange="-120 0"/>
    <general name="act_p2_left"  tendon="t_p2_left"  gaintype="fixed" biastype="affine" gainprm="0" biasprm="-{cfg.preload_passive_dist} 0 -10" forcelimited="true" forcerange="-120 0"/>
    <general name="act_p2_right" tendon="t_p2_right" gaintype="fixed" biastype="affine" gainprm="0" biasprm="-{cfg.preload_passive_dist} 0 -10" forcelimited="true" forcerange="-120 0"/>
  </actuator>
</mujoco>
"""