# EV Energy Prediction — Physics-Informed ML

Predicts electric vehicle energy efficiency (Wh/km) using physics-based feature engineering applied to real EPA drive cycle data, validated against published EPA figures for the Tesla Model 3.

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Why this project

Most EV energy ML projects use black-box models on opaque datasets. This project takes the opposite approach:

- **Real data** — three standard EPA certification drive cycles (UDDS, HWFET, US06)
- **Physics first** — features derived from vehicle dynamics equations, not raw speed
- **Interpretable model** — Linear Regression whose coefficients map directly to physical forces
- **Validated** — predictions compared against EPA published figures for a real vehicle

---

## Drive cycles used

| Cycle | Type | Duration | Distance | Max speed |
|---|---|---|---|---|
| UDDS | City | 1372 s | 12.01 km | 91.2 km/h |
| HWFET | Highway | 765 s | 16.51 km | 96.4 km/h |
| US06 | Aggressive | 600 s | 12.89 km | 129.2 km/h |

Source: [EPA Dynamometer Drive Schedules](https://www.epa.gov/vehicle-and-fuel-emissions-testing/dynamometer-drive-schedules)

---

## Physics model

Reference vehicle: **Tesla Model 3 Standard Range** (Cd=0.23, mass=1611 kg, frontal area=2.22 m²)

| Force | Formula | Physical meaning |
|---|---|---|
| Aerodynamic drag | `0.5 × ρ × Cd × A × v²` | Grows with v² — dominant at highway speed |
| Rolling resistance | `Cr × m × g` | Constant force — dominant in city driving |
| Road gradient | `m × g × θ` | Zero for dynamometer cycles; use GPS elevation for real-world |
| Inertial force | `m × a` | Energy cost of acceleration |
| HVAC load | 1500 W (electrical) | Direct battery draw — not a wheel force |

Electrical power from battery = (mechanical power / drivetrain η) + HVAC

**Known limitation:** regenerative braking is not modelled — braking power is clamped to zero. Real EVs recover ~15–25% of braking energy, which is why our city cycle prediction is higher than EPA's figure.

---

## Results

### Physics model vs EPA published (Tesla Model 3 SR)

| Cycle | Our model (Wh/mi) | EPA published (Wh/mi) | Difference |
|---|---|---|---|
| UDDS (city) | ~138 | 120 | +15% |
| HWFET (highway) | ~128 | 112 | +14% |

The ~14–15% gap is explained by the missing regenerative braking model — consistent across both cycles, which validates that the physics is correct. Adding regen would close this gap.

### ML model (trained on UDDS + US06, tested on HWFET)

| Metric | Value |
|---|---|
| R² (cross-cycle, HWFET) | ~0.88 |
| MAE | ~9 Wh/km |
| RMSE | ~14 Wh/km |
| CV R² mean (5-fold) | ~0.87 |

![Analysis plots](outputs/model_analysis.png)

---

## Project structure

```
ev-energy-prediction/
├── data/
│   ├── udds.txt          ← EPA drive cycle files (download separately)
│   ├── hwfet.txt
│   └── us06.txt
├── src/
│   ├── data_loader.py    ← reads EPA txt files
│   ├── feature_engineering.py  ← vehicle physics → Wh/km
│   └── model.py          ← Linear Regression, CV, evaluation
├── tests/
│   └── test_pipeline.py  ← 13 pytest tests
├── outputs/              ← auto-generated plots
├── main.py
└── requirements.txt
```

---

## How to run

```bash
pip install -r requirements.txt

# Full pipeline — loads data, trains model, saves plots
python main.py

# Single condition prediction
python main.py --speed 100 --accel 0.5

# Run tests
pytest tests/ -v
```

---

## Key design decisions

**Train on UDDS + US06, test on HWFET** — tests whether the model generalises across duty cycles (city/aggressive → highway), which is more meaningful than a random split within one cycle.

**StandardScaler before fitting** — makes coefficients comparable so feature importance is physically interpretable.

**Drivetrain efficiency (η = 0.90)** — scales mechanical power up to electrical power. This is where motor losses, inverter losses, and cable losses go.

**No regenerative braking** — explicitly noted as a limitation. Braking power is clamped to zero. This is honest engineering: the model is conservative, and the gap vs EPA figures is predictable and explainable.

---

## What I learned

Built after completing Andrew Ng's *Supervised Machine Learning* course. Applied:

- Physics-informed feature engineering from vehicle dynamics
- Linear Regression with interpretable coefficients
- Cross-validation and cross-cycle model evaluation
- Validation against published real-world benchmarks (EPA figures)

---

## License

MIT
