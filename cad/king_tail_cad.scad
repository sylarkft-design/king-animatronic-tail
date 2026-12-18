// ============================================================================
// COLA ANIMATRÓNICA KING (TEKKEN) — CAD PARAMÉTRICO DEFINITIVO (ESCALA 1:1)
// Calibrado a 1.85 m | 24 vértebras (756 mm) | PTFE Ø4 mm | Caja directa 68 mm
// ============================================================================

// --- PANEL DE CONTROL (Edita solo estas variables) --------------------------
VISTA             = "caja_lumbar"; // "caja_lumbar" | "caja_base_stl" | "caja_tapa_stl"
                                   // "ensamble_cola" | "kit_prueba"
                                   // "vertebra_stl" | "anillo_tpu_stl" | "polea_stl"
MODO_EXPORTACION  = false;         // false = Fluido en PC ($fn=24) | true = STL final ($fn=56)
INDICE_VERTEBRA   = 0;             // 0..11 = Proximal | 12..23 = Distal
ANGULO_PRUEBA     = 12;            // Flexión visual [deg] en "ensamble_cola" (0..15)

$fn = MODO_EXPORTACION ? 56 : 24;

// --- CONSTANTES FÍSICAS (Espejo de src/config.py) ---------------------------
N_PROX      = 12;
N_DIST      = 12;
H_PROX      = 35.0;      // Paso proximal [mm] -> 420 mm
H_DIST      = 28.0;      // Paso distal [mm]   -> 336 mm (Total: 756 mm)
D_PTFE      = 4.2;       // Tubo Bowden PTFE estándar Ø4.0 mm ext / Ø2.0 mm int
D_PIN_M3    = 3.2;       // Pasador M3 pasante (cabeza + tuerca nyloc)
CLR         = 0.30;      // Holgura lateral FDM en bisagra [mm]

// Polea antagónica doble pista
PULLEY_R    = 12.0;      // Radio efectivo de enrollado [mm]
CABLE_D     = 1.1;       // Canal para trenzado Dyneema Ø0.8 mm
HELIX_PITCH = 1.8;       // Paso axial [mm]
HELIX_TURNS = 1.75;      // Capacidad ~630 deg totales
HORN_D      = 20.4;      // Rebaje acople metálico 25T
HORN_BCD    = 14.0;      // Círculo de 4 tornillos M3

// Caja lumbar directa (68 mm de fondo, 4x Feetech STS3215)
BOX_W       = 188.0;     // Ancho [mm] (eje X)
BOX_H       = 140.0;     // Alto [mm]  (eje Y)
BOX_D       = 68.0;      // Profundidad total [mm] (eje Z)
WALL_BACK   = 5.0;       // Placa lumbar trasera (cinturón trekking)
WALL_SIDE   = 4.0;       // Paredes perimetrales
LID_T       = 5.0;       // Espesor tapa frontal desmontable
MOUNT_PITCH = 64.0;      // Ángulo de salida anatómica sacro [deg]

// Cotas reales Feetech STS3215 [mm]
SRV_L       = 45.2;      // Largo cuerpo
SRV_W       = 24.7;      // Ancho cuerpo
SRV_H       = 35.0;      // Alto desde base hasta cara de acople
SRV_TAB_L   = 54.5;      // Largo total con orejas de montaje
SRV_HOLE_DX = 49.5;      // Distancia entre centros de tornillos M3

// --- FUNCIONES DE CONICIDAD POR ÍNDICE (0..23) ------------------------------
function lerp(a, b, u) = a + (b - a) * u;
function is_prox(i)    = i < N_PROX;
function v_H(i)        = is_prox(i) ? H_PROX : H_DIST;
function v_gap(i)      = is_prox(i) ? 10.5 : 9.0;
function v_Dext(i)     = is_prox(i) ? lerp(66.0, 48.0, i / (N_PROX - 1))
                                    : lerp(46.0, 36.0, (i - N_PROX) / (N_DIST - 1));
function v_dext(i)     = is_prox(i) ? lerp(28.0, 19.0, i / (N_PROX - 1))
                                    : lerp(16.0, 12.5, (i - N_PROX) / (N_DIST - 1));
function v_dint(i)     = (i == N_PROX - 1) ? 10.5 : 9.5;
function v_tab_t(i)    = is_prox(i) ? 5.0 : 4.4;
function v_ear_t(i)    = is_prox(i) ? 3.5 : 3.0;
function v_hinge_r(i)  = is_prox(i) ? 4.0 : 3.5;
function v_tpu_rin(i)  = is_prox(i) ? lerp(13.8, 12.6, i / (N_PROX - 1))
                                    : lerp(9.5,  7.6,  (i - N_PROX) / (N_DIST - 1));
function v_tpu_rout(i) = is_prox(i) ? lerp(23.0, 15.8, i / (N_PROX - 1))
                                    : lerp(12.6, 9.8,  (i - N_PROX) / (N_DIST - 1));

// ============================================================================
// 1. VÉRTEBRA ARTICULADA ORTOGONAL (PETG)
// ============================================================================
module oreja_bisagra(espesor, z_cuerpo, z_eje, r_oreja) {
    hull() {
        translate([0, 0, z_eje])
            rotate([0, 90, 0])
                cylinder(h = espesor, r = r_oreja, center = true);
        translate([0, 0, z_cuerpo])
            cube([espesor, 2 * r_oreja, 0.6], center = true);
    }
}

module vertebra_ortogonal(i = 0) {
    H        = v_H(i);
    gap      = v_gap(i);
    D_ext    = v_Dext(i);
    d_ext    = v_dext(i);
    d_int    = v_dint(i);
    tab_t    = v_tab_t(i);
    ear_t    = v_ear_t(i);
    hinge_r  = v_hinge_r(i);
    tpu_rin  = v_tpu_rin(i);
    tpu_rout = v_tpu_rout(i);
    tpu_lip  = 1.2;

    z_bot    = gap / 2;
    z_top    = H - gap / 2;
    h_body   = z_top - z_bot;
    ear_off  = tab_t / 2 + CLR + ear_t / 2;

    difference() {
        union() {
            // Cuerpo principal
            translate([0, 0, z_bot])
                cylinder(h = h_body, d = D_ext);

            // Horquilla hembra inferior (pasador en eje X)
            for (sx = [-1, 1]) {
                translate([sx * ear_off, 0, 0])
                    oreja_bisagra(ear_t, z_bot + 1.0, 0, hinge_r);
            }

            // Lengüeta macho superior (pasador en eje Y)
            rotate([0, 0, 90])
                oreja_bisagra(tab_t, z_top - 1.0, H, hinge_r);
        }

        // Orificios pasadores M3 ortogonales
        rotate([0, 90, 0])
            cylinder(h = D_ext, d = D_PIN_M3, center = true);
        translate([0, 0, H])
            rotate([90, 0, 0])
                cylinder(h = D_ext, d = D_PIN_M3, center = true);

        // 4 canales externos para tubo PTFE Ø4 mm (0, 90, 180, 270 deg)
        for (a = [0 : 90 : 270]) {
            rotate([0, 0, a])
                translate([d_ext, 0, z_bot - 1])
                    cylinder(h = h_body + 2, d = D_PTFE);
        }

        // 4 canales internos distales rotados 45 deg (solo segmento proximal)
        if (is_prox(i)) {
            for (a = [45 : 90 : 315]) {
                rotate([0, 0, a])
                    translate([d_int, 0, z_bot - 1])
                        cylinder(h = h_body + 2, d = D_PTFE);
            }
        }

        // Rebajes de asentamiento para anillos TPU
        for (zr = [z_bot - 0.1, z_top - tpu_lip + 0.1]) {
            translate([0, 0, zr])
                difference() {
                    cylinder(h = tpu_lip, r = tpu_rout + 0.25);
                    cylinder(h = tpu_lip + 0.2, r = tpu_rin - 0.25);
                }
        }

        // Aligeramiento de masa en vértebras proximales grandes
        if (is_prox(i) && D_ext > 54) {
            for (a = [45 : 90 : 315]) {
                rotate([0, 0, a])
                    translate([D_ext / 2 - 4.5, 0, (z_bot + z_top) / 2])
                        cylinder(h = h_body * 0.55, d = 7.5, center = true);
            }
        }
    }
}

// ============================================================================
// 2. ANILLO AMORTIGUADOR INTERVERTEBRAL (TPU 85A / 95A)
// ============================================================================
module anillo_tpu(i = 0) {
    gap      = v_gap(i);
    tpu_rin  = v_tpu_rin(i);
    tpu_rout = v_tpu_rout(i);
    tpu_lip  = 1.2;
    h_tpu    = gap + 2 * (tpu_lip - 0.2);
    r_mid    = (tpu_rin + tpu_rout) / 2;

    difference() {
        cylinder(h = h_tpu, r = tpu_rout);
        translate([0, 0, -0.5])
            cylinder(h = h_tpu + 1.0, r = tpu_rin);

        // Ranuras radiales de alivio para compresión progresiva
        for (a = [0 : 45 : 315]) {
            rotate([0, 0, a])
                translate([r_mid, 0, h_tpu / 2])
                    rotate([0, 90, 0])
                        cylinder(h = (tpu_rout - tpu_rin) + 4, d = gap * 0.34, center = true);
        }
    }
}

// ============================================================================
// 3. POLEA ANTAGÓNICA DE DOBLE PISTA (Rápida en preview | Helicoidal en STL)
// ============================================================================
module surco_helicoidal(z_inicio, sentido) {
    step = 18;
    total_deg = 360 * HELIX_TURNS;
    r_cut = PULLEY_R + CABLE_D * 0.35;

    for (a = [0 : step : total_deg - step]) {
        z1 = z_inicio + (a / 360) * HELIX_PITCH;
        z2 = z_inicio + ((a + step) / 360) * HELIX_PITCH;
        hull() {
            translate([r_cut * cos(sentido * a), r_cut * sin(sentido * a), z1])
                sphere(d = CABLE_D * 1.15, $fn = 12);
            translate([r_cut * cos(sentido * (a + step)), r_cut * sin(sentido * (a + step)), z2])
                sphere(d = CABLE_D * 1.15, $fn = 12);
        }
    }
}

module polea_doble_pista() {
    flange_h = 1.8;
    mid_wall = 2.2;
    track_h  = HELIX_TURNS * HELIX_PITCH + CABLE_D;
    total_h  = 2 * flange_h + 2 * track_h + mid_wall;
    r_drum   = PULLEY_R + CABLE_D * 0.5;
    r_flange = r_drum + 2.8;
    z_t1     = flange_h + CABLE_D * 0.6;
    z_t2     = flange_h + track_h + mid_wall + CABLE_D * 0.6;

    difference() {
        union() {
            cylinder(h = total_h, r = r_drum);
            cylinder(h = flange_h, r = r_flange);
            translate([0, 0, flange_h + track_h])
                cylinder(h = mid_wall, r = r_flange - 0.6);
            translate([0, 0, total_h - flange_h])
                cylinder(h = flange_h, r = r_flange);
        }

        if (MODO_EXPORTACION) {
            surco_helicoidal(z_t1,  1);
            surco_helicoidal(z_t2, -1);
        } else {
            // Vista previa instantánea sin lag (surcos anulares representativos)
            for (zt = [z_t1 + 0.8, z_t2 + 0.8]) {
                translate([0, 0, zt])
                    rotate_extrude()
                        translate([r_drum, 0, 0])
                            circle(d = CABLE_D * 1.3, $fn = 12);
            }
        }

        // Túneles de nudo interno
        translate([0, 0, z_t1]) rotate([0, 90, 0])   cylinder(h = r_flange + 2, d = 1.8);
        translate([0, 0, z_t2]) rotate([0, 90, 180]) cylinder(h = r_flange + 2, d = 1.8);

        // Rebaje acople 25T y 4 orificios M3
        translate([0, 0, -0.1]) cylinder(h = 2.6, d = HORN_D);
        translate([0, 0, -1])   cylinder(h = total_h + 2, d = 7.0);
        for (a = [45 : 90 : 315]) {
            rotate([0, 0, a])
                translate([HORN_BCD / 2, 0, -1])
                    cylinder(h = total_h + 2, d = 3.2);
        }
    }
}

// ============================================================================
// 4. CAJA LUMBAR DIRECTA DE 68 mm (4x Feetech STS3215 + ESP32-S3 + IMU)
//    Coordenadas: X = ancho (188), Y = alto (140), Z = fondo (0 espalda -> 68 cola)
// ============================================================================
module caja_redondeada(w, h, d, r = 10) {
    hull() {
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * (w / 2 - r), sy * (h / 2 - r), 0])
                cylinder(h = d, r = r);
        }
    }
}

// Cuna de montaje para un STS3215 con eje apuntando hacia el origen (Y = 0)
module cuna_servo_sts() {
    z_srv_bot = WALL_BACK + 10.0;      // Eleva el eje al plano Z = 27.35 mm
    z_srv_mid = z_srv_bot + SRV_W / 2;
    tab_y     = 26.0;                  // Distancia desde la base del servo a sus orejas

    // Dos pilares rígidos con orificios M3 para las orejas del servo
    for (sx = [-1, 1]) {
        difference() {
            translate([sx * (SRV_HOLE_DX / 2), tab_y - 3.5, WALL_BACK])
                cube([9.0, 7.0, z_srv_mid + SRV_W / 2 - WALL_BACK + 2], center = false);
            // Par de orificios M3 por oreja
            for (dz = [-5.0, 5.0]) {
                translate([sx * (SRV_HOLE_DX / 2) + 4.5, tab_y - 5, z_srv_mid + dz])
                    rotate([-90, 0, 0])
                        cylinder(h = 12, d = 3.0);
            }
        }
    }
    // Tope trasero bajo el cuerpo del servo
    translate([-SRV_L / 2, 0, WALL_BACK])
        cube([SRV_L, 6.0, 10.0]);
}

// Referencia fantasma (%): servo Feetech STS3215 + polea (NO se exporta a STL)
module ghost_servo_con_polea() {
    z_mid = WALL_BACK + 10.0 + SRV_W / 2;
    %color("#1e293b", 0.55) {
        // Cuerpo servo
        translate([-SRV_L / 2, 0, z_mid - SRV_W / 2])
            cube([SRV_L, SRV_H, SRV_W]);
        // Orejas de fijación
        translate([-SRV_TAB_L / 2, 24.0, z_mid - SRV_W / 2])
            cube([SRV_TAB_L, 2.5, SRV_W]);
    }
    // Polea acoplada al eje (apunta hacia +Y en sistema local de cuna)
    %color("#f59e0b", 0.75)
        translate([0, SRV_H + 1.0, z_mid])
            rotate([-90, 0, 0])
                polea_doble_pista();
}

module caja_lumbar_base() {
    base_d = BOX_D - LID_T;  // 63 mm cuerpo + 5 mm tapa = 68 mm exactos
    wing_w = 18.0;           // Aletas laterales para cinturón trekking 50 mm

    difference() {
        union() {
            // Cuerpo principal de la caja
            caja_redondeada(BOX_W, BOX_H, base_d, r = 12);

            // Aletas lumbares ergonómicas para correa de 50 mm
            translate([0, 0, 0])
                caja_redondeada(BOX_W + 2 * wing_w, 72.0, WALL_BACK + 3.0, r = 8);
        }

        // Cavidad interna principal
        translate([0, 0, WALL_BACK])
            caja_redondeada(BOX_W - 2 * WALL_SIDE, BOX_H - 2 * WALL_SIDE, base_d + 2, r = 9);

        // Ranuras verticales para cinturón de mochila (54 x 8 mm)
        for (sx = [-1, 1]) {
            translate([sx * (BOX_W / 2 + wing_w / 2), 0, -1])
                cube([8.0, 54.0, WALL_BACK + 6], center = true);
        }

        // Rejillas de ventilación pasiva lateral (arriba y abajo)
        for (sy = [-1, 1], dx = [-45 : 15 : 45]) {
            translate([dx, sy * (BOX_H / 2), base_d * 0.55])
                cube([6.0, 12.0, 18.0], center = true);
        }

        // Puerto lateral para cable de batería 3S2P + interruptor Kill Switch
        translate([BOX_W / 2, -48, 22])
            rotate([0, 90, 0])
                cylinder(h = 12, d = 12.0, center = true);
    }

    // 4 cunas de montaje STS3215 (2 Pitch laterales + 2 Yaw superior/inferior)
    // Ejes apuntando hacia el centro -> poleas tangentes hacia +Z (0° de giro!)
    translate([-86, 0, 0]) rotate([0, 0, -90]) cuna_servo_sts(); // Proximal Pitch (Izq)
    translate([ 86, 0, 0]) rotate([0, 0,  90]) cuna_servo_sts(); // Distal Pitch   (Der)
    translate([0,  65, 0]) rotate([0, 0, 180]) cuna_servo_sts(); // Proximal Yaw   (Arr)
    translate([0, -65, 0]) rotate([0, 0,   0]) cuna_servo_sts(); // Distal Yaw     (Abj)

    // 4 torretas de esquina con orificio M3 para cerrar la tapa frontal
    for (sx = [-1, 1], sy = [-1, 1]) {
        difference() {
            translate([sx * (BOX_W / 2 - 9), sy * (BOX_H / 2 - 9), WALL_BACK])
                cylinder(h = base_d - WALL_BACK, d = 10.0);
            translate([sx * (BOX_W / 2 - 9), sy * (BOX_H / 2 - 9), base_d - 12])
                cylinder(h = 14.0, d = 2.9);
        }
    }

    // Separadores internos en esquina superior izquierda para ESP32-S3 (55 x 28 mm)
    for (dx = [-23, 23], dy = [-11, 11]) {
        translate([-61 + dx, 48 + dy, WALL_BACK])
            difference() {
                cylinder(h = 6.0, d = 5.5);
                cylinder(h = 7.0, d = 2.2);
            }
    }

    // Plataforma rígida en esquina superior derecha para IMU ICM-42688-P
    translate([58, 48, WALL_BACK])
        cube([24, 20, 4.0], center = true);
}

module caja_lumbar_tapa() {
    difference() {
        union() {
            // Tapa frontal plana (5 mm)
            caja_redondeada(BOX_W, BOX_H, LID_T, r = 12);

            // Collarín central de salida de la cola (66 mm ext, guía de los 8 PTFE)
            translate([0, 0, LID_T])
                cylinder(h = 14.0, d1 = 76.0, d2 = 66.0);
        }

        // 4 salidas externas PTFE (0, 90, 180, 270 deg)
        for (a = [0 : 90 : 270]) {
            rotate([0, 0, a])
                translate([28.0, 0, -1])
                    cylinder(h = 22.0, d = D_PTFE + 0.3);
        }

        // 4 salidas internas PTFE (45, 135, 225, 315 deg)
        for (a = [45 : 90 : 315]) {
            rotate([0, 0, a])
                translate([9.5, 0, -1])
                    cylinder(h = 22.0, d = D_PTFE + 0.3);
        }

        // Orificio central de paso para cordón elástico / ventilación
        translate([0, 0, -1])
            cylinder(h = 22.0, d = 10.0);

        // 4 tornillos M3 de cierre en las esquinas
        for (sx = [-1, 1], sy = [-1, 1]) {
            translate([sx * (BOX_W / 2 - 9), sy * (BOX_H / 2 - 9), -1])
                cylinder(h = LID_T + 2, d = 3.4);
        }

        // Ranuras de ventilación frontal sobre motores
        for (sx = [-1, 1], dy = [-18 : 9 : 18]) {
            translate([sx * 64, dy, -1])
                cube([24, 4.0, LID_T + 2], center = true);
        }
    }
}

// ============================================================================
// 5. SELECTOR DE VISTAS Y EXPORTACIÓN STL
// ============================================================================
if (VISTA == "caja_lumbar") {
    // Vista de ingeniería: caja de 68 mm + 4 servos/poleas fantasma + tapa semitransparente
    color("#334155") caja_lumbar_base();
    translate([-86, 0, 0]) rotate([0, 0, -90]) ghost_servo_con_polea();
    translate([ 86, 0, 0]) rotate([0, 0,  90]) ghost_servo_con_polea();
    translate([0,  65, 0]) rotate([0, 0, 180]) ghost_servo_con_polea();
    translate([0, -65, 0]) rotate([0, 0,   0]) ghost_servo_con_polea();

    // Tapa levantada 25 mm para inspeccionar el interior sin tapar los motores
    %color("#64748b", 0.35)
        translate([0, 0, BOX_D - LID_T + 25])
            caja_lumbar_tapa();

    // Referencia visual ESP32-S3 y placa IMU en esquinas superiores
    %color("#16a34a", 0.65) translate([-61, 48, WALL_BACK + 8]) cube([55, 28, 4], center = true);
    %color("#2563eb", 0.65) translate([ 58, 48, WALL_BACK + 8]) cube([20, 16, 3], center = true);

} else if (VISTA == "caja_base_stl") {
    caja_lumbar_base();

} else if (VISTA == "caja_tapa_stl") {
    caja_lumbar_tapa();

} else if (VISTA == "ensamble_cola") {
    // 4 vértebras cónicas apiladas articulando en ejes ortogonales
    color("#d97706") vertebra_ortogonal(0);
    color("#1f2937", 0.8) translate([0, 0, v_H(0) - v_gap(0)/2 - 1.0]) anillo_tpu(0);

    translate([0, 0, v_H(0)]) rotate([0, ANGULO_PRUEBA, 0]) rotate([0, 0, 90]) {
        color("#f59e0b") vertebra_ortogonal(1);
        color("#1f2937", 0.8) translate([0, 0, v_H(1) - v_gap(1)/2 - 1.0]) anillo_tpu(1);

        translate([0, 0, v_H(1)]) rotate([0, ANGULO_PRUEBA, 0]) rotate([0, 0, 90]) {
            color("#d97706") vertebra_ortogonal(2);
            color("#1f2937", 0.8) translate([0, 0, v_H(2) - v_gap(2)/2 - 1.0]) anillo_tpu(2);

            translate([0, 0, v_H(2)]) rotate([0, ANGULO_PRUEBA, 0]) rotate([0, 0, 90])
                color("#b45309") vertebra_ortogonal(3);
        }
    }

} else if (VISTA == "kit_prueba") {
    // Kit físico de calibración (~75 g): 3 vértebras + 2 anillos TPU + 1 polea en cama plana
    for (k = [0 : 2]) {
        translate([k * 74, 0, v_hinge_r(k)]) color("#d97706") vertebra_ortogonal(k);
    }
    for (k = [0 : 1]) {
        translate([k * 58, 72, 0]) color("#1f2937") anillo_tpu(k);
    }
    translate([148, 72, 0]) color("#334155") polea_doble_pista();

} else if (VISTA == "vertebra_stl") {
    translate([0, 0, v_hinge_r(INDICE_VERTEBRA)])
        vertebra_ortogonal(INDICE_VERTEBRA);

} else if (VISTA == "anillo_tpu_stl") {
    anillo_tpu(INDICE_VERTEBRA);

} else if (VISTA == "polea_stl") {
    polea_doble_pista();
}