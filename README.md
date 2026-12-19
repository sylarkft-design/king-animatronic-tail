# King (Tekken) — Cola Animatrónica Continua (Escala 1:1)

Gemelo digital, controlador bioinspirado y diseño CAD paramétrico para una cola animatrónica *wearable* inspirada en **King (*Tekken*)** y la biomecánica real del jaguar (*Panthera onca*), calibrada a una estatura de **1.85 m**.

El sistema combina **dinámica pasiva por gravedad e inercia** (caída relajada estilo *gameplay* cuando el usuario camina o gira) con **ondas viajeras activas en "S"** generadas por osciladores no lineales y moduladas en tiempo real por bioseñales (ECG/HRV + IMU) o comandos manuales.

![Resumen de validación física en MuJoCo](results/summary_report.png)

---

## 1. Decisiones clave de arquitectura

* **Columna de 24 vértebras ortogonales alternadas (*Pitch → Yaw*):** Reemplaza las varillas elásticas continuas (que o pandean bajo carga o quedan demasiado rígidas en reposo) por juntas rotatorias alternadas con anillos amortiguadores de **TPU 85A/95A**. Permite caída 100 % relajada bajo gravedad y alta resistencia a la compresión axial sin torsión.
* **4 actuadores en vez de 6 (pares antagónicos desacoplados):** Al alternar ejes a $90^\circ$, cada par opuesto de tendones conserva simetría de longitud ($\Delta l_+ = -\Delta l_-$), permitiendo usar 4 poleas helicoidales de doble pista con cero holgura.
* **Diseño anti-pandeo y perfil cónico:** Doble guía de tubo **PTFE Ø4 mm** pegada a cada junta (reduce el pandeo compresivo $k_{\text{neg}} = -P a / 2$ en ~78 %) y radio de tendones decreciente ($28 \to 18\text{ mm}$ proximal; $15 \to 9\text{ mm}$ distal) para igualar el momento gravitatorio sin quiebres centrales.
* **Caja lumbar directa de 68 mm:** Los 4 servos **Feetech STS3215** montan enfrentados en cruz para que los 8 tendones salgan tangentes hacia la cola sin curvas de $90^\circ$ (eficiencia mecánica $\eta \approx 85\%$).

---

## 2. Especificaciones y resultados medidos en MuJoCo

| Parámetro | Valor (Escala 1:1 — 1.85 m) | Notas de validación |
| :--- | :--- | :--- |
| **Longitud total ($L_1 + L_2$)** | 756 mm (420 + 336 mm) | 12 vértebras proximales + 12 distales; ángulo sacro $-64^\circ$ |
| **Masa colgante de la cola** | 480 g (300 g + 180 g) | Distribución cónica para minimizar inercia rotacional |
| **Actuadores objetivo** | 4× Feetech STS3215 (12 V) | 30 kg·cm pico / 10 kg·cm continuos; bus serial multivuelta |
| **Tensión pico en tendones** | ~51 N (prox.) / ~17 N (dist.) | Hilo trenzado Dyneema Ø0.8 mm (carga rotura superior a 600 N) |
| **Torque pico en poleas ($r_p = 12\text{ mm}$)** | ~0.72 N·m (7.3 kg·cm) | Factor de seguridad superior a 3× respecto al bloqueo del servo |
| **Altura mínima libre al suelo** | ~14.3 cm | En postura erguida con caída pasiva completa ($\lambda = 0$) |

---

## 3. Arquitectura de control

El movimiento se gobierna mediante una ley de **impedancia variable** con autoridad física $\lambda(t) \in [0, 1]$:

1. **Fusión biométrica (`src/cpg.py`):** Combina frecuencia cardíaca (BPM), variabilidad cardíaca (HRV / RMSSD) y aceleración de cadera (IMU) para calcular un índice continuo de activación simpática (*arousal*), evitando falsos disparos de estrés durante la caminata.
2. **CPG de Hopf acoplado (RK4):** Dos osciladores con ciclo límite estable generan el desfase de onda viajera en "S" sin saltos de fase al variar frecuencia o amplitud, junto con un filtro postural de 2.º orden críticamente amortiguado.
3. **Override manual ($C^2$):** Ventana quíntica de mínimo *jerk* para inyectar gestos de combate (como el latigazo rápido) y devolver suavemente el control al CPG.

---

## 4. Estructura del repositorio

```text
king-animatronic-tail/
├── cad/
│   └── king_tail_cad.scad     # CAD paramétrico 1:1 (vértebras, TPU, polea, caja 68 mm)
├── src/
│   ├── config.py              # Constantes físicas y criterio anti-pandeo
│   ├── cpg.py                 # Fusión BPM/HRV/IMU, CPG de Hopf y override manual
│   ├── mujoco_builder.py      # Generador procedural del modelo MJCF de 24 vértebras
│   ├── simulate.py            # Ejecutor MuJoCo (--headless rápido o --view 3D)
│   └── analyze.py             # Exportación de telemetría CSV y gráficas
├── tests/
│   └── test_physics.py        # Validación automática (anti-pandeo, límites, pull-only)
├── results/
│   ├── summary_report.png     # Gráfica de validación generada por el simulador
│   └── telemetry.csv          # Series temporales completas de la simulación
└── requirements.txt
```

---

## 5. Instalación y uso rápido

```bash
# 1. Crear y activar entorno virtual
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Ejecutar pruebas unitarias de física y control
python -m pytest -v

# 4. Correr simulación rápida sin GUI y regenerar gráficas/CSV
python -m src.simulate

# 5. Abrir visor 3D interactivo de MuJoCo
python -m src.simulate --view
```

Para inspeccionar o exportar las piezas `.stl` en **OpenSCAD**, abre `cad/king_tail_cad.scad`, selecciona la pieza en `VISTA` (`"caja_lumbar"`, `"kit_prueba"`, `"vertebra_stl"`, `"anillo_tpu_stl"`, `"polea_stl"`) y activa `MODO_EXPORTACION = true` antes de renderizar (`F6`).

---

## 6. Validación de Hardware Realista (`v1.1`)

Para cerrar la brecha entre la simulación ideal y el hardware físico real (servos no reversibles **Feetech STS3215**, **IMU ICM-42688-P** ruidosa y banda pectoral **BLE**), la versión `v1.1` incorpora dos módulos validados con pruebas automáticas (`11 passed`):

* **Control de Admitancia Virtual por IMU (`src/admittance.py`):** Integra a 250 Hz un modelo lagrangiano reducido de las 24 vértebras excitado por lecturas ruidosas de IMU para reproducir la inercia pasiva usando servos en modo posición rígida.
  * Correlación frente a física pasiva ideal: **`r = 0.879`**
  * Error lateral de punta (RMSE): **`23.12 cm` (rígido) → `11.80 cm` (con Admitancia)**
  * Torque pico en modo pasivo: **`0.34 N·m`** (vs. `0.98 N·m` continuos del STS3215)
* **Filtro de Artefactos R-R + HMM Bayesiano (`src/biometrics.py`):** Filtra latidos perdidos y dobles disparos (regla de Malik) y estima el estado emocional mediante un filtro *Forward* a 4 Hz acoplado directamente al CPG.
  * Precisión de estado bajo ruido y artefactos: **`74.6 %` (v1.0) → `89.6 %` (HMM v1.1)**
  * Cambios de estado (ideal = 3): **`15` (v1.0) → `3` (HMM v1.1)**, con **0 falsos combates**

![Validación de Admitancia Virtual por IMU](results/admittance_validation.png)

![Validación del Filtro Bayesiano HMM](results/biometrics_validation.png)

---

## 7. Hoja de ruta

- [x] **v1.0:** Gemelo digital en MuJoCo (24 vértebras + 8 tendones), CPG de Hopf, fusión biométrica base, pruebas automáticas y CAD paramétrico 1:1.
- [x] **v1.1:** Control de Admitancia Virtual por IMU (250 Hz) para servos no reversibles y filtro probabilístico HMM sobre intervalos $R\text{-}R$ con artefactos.
- [ ] **v2.0 (Siguiente):** Estudio de ablación de Dinámica Residual (*Sim-to-Real* compensando fricción de cables, histéresis de espuma y arrastre del pelaje con ML ligero).
- [ ] **Hardware:** Impresión del kit de calibración (3 vértebras), firmware en ESP32-S3 y ensamble físico 1:1.