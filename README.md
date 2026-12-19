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
│   └── king_tail_cad.scad         # CAD paramétrico 1:1 (vértebras, TPU, polea, caja 68 mm)
├── src/
│   ├── config.py                  # Constantes físicas y criterio anti-pandeo
│   ├── cpg.py                     # Fusión BPM/HRV/IMU, CPG de Hopf y override manual
│   ├── mujoco_builder.py          # Generador procedural del modelo MJCF de 24 vértebras
│   ├── simulate.py                # Ejecutor MuJoCo (--headless rápido o --view 3D)
│   ├── analyze.py                 # Exportación de telemetría CSV y gráficas
│   ├── admittance.py              # Control de Admitancia Virtual por IMU (250 Hz)
│   ├── biometrics.py              # Filtro de artefactos R-R (Malik) + HMM Bayesiano (4 Hz)
│   └── residual.py                # Dinámica Residual Sim-to-Real + estudio de ablación
├── tests/
│   ├── test_physics.py            # Pruebas de física base, anti-pandeo y límites STS3215
│   ├── test_admittance.py         # Pruebas de Admitancia Virtual y rechazo de ruido IMU
│   ├── test_biometrics.py         # Pruebas de rechazo R-R y estabilidad HMM
│   └── test_residual.py           # Pruebas de footprint ESP32-S3 y ablación OOD
├── results/
│   ├── summary_report.png         # Validación física completa (v1.0)
│   ├── admittance_validation.png  # Benchmark Admitancia IMU (v1.1)
│   ├── biometrics_validation.png  # Benchmark Filtro HMM (v1.1)
│   ├── residual_ablation.png      # Ablación Sim-to-Real (v2.0)
│   └── telemetry.csv              # Series temporales de la simulación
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

## 7. Dinámica Residual *Sim-to-Real* (`v2.0`)

Para compensar perturbaciones reales no modeladas al vestir el esqueleto (**+40 % masa** de espuma y pelaje, **+65 % rigidez**, **2.4× amortiguamiento**, **12× fricción seca de Coulomb** y elasticidad de cables con $\eta = 72\%$), `src/residual.py` entrena en NumPy puro un modelo **Híbrido Physics-Informed + Random Fourier Features** de **564 parámetros (`2.20 KB` RAM, entrenamiento en `53 ms`)**.

Evaluado sobre una maniobra no vista de 12 s (tramo *In-Distribution* de Acecho + tramo *Out-of-Distribution* de Combate erguido y latigazo rápido):

| Controlador | In-Distribution | OOD (Combate + Latigazo) | RMSE Total | Reducción vs. Nominal |
| :--- | :---: | :---: | :---: | :---: |
| **1. Nominal (solo física)** | `2.42°` | `8.14°` | `5.92°` | — |
| **2. ML Puro Caja Negra (RFF)** | `10.71°` | `24.91°` | `18.83°` | `-218.1 %` (colapsa en OOD) |
| **3. Híbrido Física + Residuo** | **`0.91°`** | **`2.24°`** | **`1.68°`** | **`-71.6 %`** |

* Torque pico del controlador híbrido en la planta perturbada: **`0.65 N·m`** (margen superior a 4.5× frente al bloqueo de `2.94 N·m` del STS3215).
* Suite completa de validación: **`13 passed`** (`python -m pytest -v`).

![Estudio de Ablación Sim-to-Real v2.0](results/residual_ablation.png)

---

## 8. Hoja de ruta

- [x] **v1.0:** Gemelo digital en MuJoCo (24 vértebras + 8 tendones), CPG de Hopf, fusión biométrica base, pruebas automáticas y CAD paramétrico 1:1.
- [x] **v1.1:** Control de Admitancia Virtual por IMU (250 Hz) para servos no reversibles y filtro probabilístico HMM sobre intervalos $R\text{-}R$ con artefactos.
- [x] **v2.0:** Estudio de ablación de Dinámica Residual (*Sim-to-Real* compensando pelaje, espuma y fricción con 2.20 KB para ESP32-S3).
- [ ] **v2.1 (Siguiente):** Exportador automático de pesos a `C++` (`tail_controller.h`) y arquitectura de firmware en tiempo real para **ESP32-S3** (FreeRTOS: lazo IMU/Admitancia a 250 Hz + BLE/HMM a 4 Hz).
- [ ] **Hardware:** Impresión del kit de calibración (3 vértebras), ensamble de la caja lumbar de 68 mm y calibración física 1:1.