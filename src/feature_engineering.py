"""
src/feature_engineering.py

Physics-based feature engineering from EPA drive cycle speed profiles.

Reference vehicle: Tesla Model 3 Standard Range
    — chosen because EPA publishes official efficiency figures we can validate against

Vehicle parameters:
    Mass         : 1611 kg   (kerb weight)
    Cd           : 0.23      (drag coefficient)
    Frontal area : 2.22 m²
    Cr           : 0.010     (rolling resistance coefficient)
    HVAC load    : 1500 W
    Drivetrain η : 0.90      (motor + inverter efficiency)

Physics:
    F_drag    = 0.5 * ρ * Cd * A * v²      aerodynamic resistance
    F_roll    = Cr * m * g                  rolling resistance (speed-independent)
    F_grade   = m * g * θ                  gradient force
    F_inertia = m * a                       Newton's 2nd law
    P_mech    = F_total * v                 mechanical power at wheels
    P_elec    = P_mech / η + P_hvac        electrical power from battery
    E         = P_elec * Δt               energy per timestep (Joules)
"""

import numpy as np
import pandas as pd

# ── Vehicle constants ──────────────────────────────────────────────────────────
RHO            = 1.225   # Air density, sea level 15°C (kg/m³)
CD             = 0.23    # Drag coefficient (Tesla Model 3)
A              = 2.22    # Frontal area (m²)
CR             = 0.010   # Rolling resistance coefficient
MASS           = 1611    # Kerb weight (kg)
G              = 9.81    # Gravity (m/s²)
DT             = 1.0     # Timestep (s) — EPA cycles are 1 Hz
HVAC_POWER_W   = 1500    # HVAC electrical load (W)
DRIVETRAIN_EFF = 0.90    # Motor + inverter efficiency


def add_features(df: pd.DataFrame, add_hvac: bool = True) -> pd.DataFrame:
    """
    Adds physics-based power and energy features to a drive cycle DataFrame.

    Parameters
    ----------
    df       : output of data_loader.load_cycle() — must have 'speed_kmh'
    add_hvac : include HVAC auxiliary load (default True)

    Returns
    -------
    DataFrame with physics features and Wh/km efficiency metric.
    Rows where vehicle is stopped (speed = 0) are removed — Wh/km undefined.
    """
    df = df.copy()

    # Unit conversion
    df["speed_ms"] = df["speed_kmh"] / 3.6

    # Acceleration: Δv between consecutive 1-second rows
    df["acceleration_ms2"] = df["speed_ms"].diff().fillna(0) / DT

    # Aerodynamic drag — grows with v², dominant at highway speeds
    df["drag_force_n"] = 0.5 * RHO * CD * A * df["speed_ms"] ** 2
    df["drag_power_w"] = df["drag_force_n"] * df["speed_ms"]

    # Rolling resistance — constant force, dominant at low city speeds
    df["roll_force_n"] = CR * MASS * G
    df["roll_power_w"] = df["roll_force_n"] * df["speed_ms"]

    # Road gradient — EPA dynamometer cycles are flat (gradient = 0)
    # Feature kept for completeness; replace with GPS elevation for real-world use
    df["gradient"]      = 0.0
    df["grade_force_n"] = MASS * G * df["gradient"]
    df["grade_power_w"] = df["grade_force_n"] * df["speed_ms"]

    # Inertial force — energy cost of accelerating the vehicle mass
    # Negative during braking — clamped to 0 (no regenerative braking model)
    # This is a known limitation: real EVs recover ~15-25% of braking energy
    df["inertia_force_n"] = MASS * df["acceleration_ms2"]
    df["inertia_power_w"] = (df["inertia_force_n"] * df["speed_ms"]).clip(lower=0)

    # HVAC: direct electrical load, not a mechanical force
    df["hvac_power_w"] = HVAC_POWER_W if add_hvac else 0.0

    # Mechanical power at wheels (sum of all resistive + inertial forces)
    df["mech_power_w"] = (
        df["drag_power_w"]
        + df["roll_power_w"]
        + df["grade_power_w"]
        + df["inertia_power_w"]
    )

    # Electrical power drawn from battery
    # Mechanical load scaled up by drivetrain losses + HVAC added directly
    df["elec_power_w"] = (df["mech_power_w"] / DRIVETRAIN_EFF) + df["hvac_power_w"]

    # Energy per timestep: E (J) = P (W) × t (s)
    df["energy_j"]   = df["elec_power_w"] * DT
    df["energy_kwh"] = df["energy_j"] / 3_600_000

    # Distance per timestep: d (m) = v (m/s) × t (s)
    df["distance_m"]  = df["speed_ms"] * DT
    df["distance_km"] = df["distance_m"] / 1000

    # Efficiency metric — drop stopped rows (distance = 0)
    df = df[df["distance_km"] > 0].copy()
    df["wh_per_km"] = (df["energy_kwh"] * 1000) / df["distance_km"]

    return df.reset_index(drop=True)


def cycle_summary(df: pd.DataFrame) -> dict:
    """
    Computes aggregate efficiency for a full processed drive cycle.

    Uses total energy / total distance — NOT the mean of per-row Wh/km.
    This is the correct way to compute cycle efficiency, matching how
    EPA derives its published figures.
    """
    total_energy_kwh  = df["energy_kwh"].sum()
    total_distance_km = df["distance_km"].sum()
    total_distance_mi = total_distance_km / 1.60934

    return {
        "total_energy_kwh" : round(total_energy_kwh, 3),
        "total_distance_km": round(total_distance_km, 2),
        "wh_per_km"        : round((total_energy_kwh * 1000) / total_distance_km, 1),
        "wh_per_mile"      : round((total_energy_kwh * 1000) / total_distance_mi, 1),
    }
