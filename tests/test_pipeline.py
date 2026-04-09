"""
tests/test_pipeline.py

Run with:  pytest tests/ -v

Tests cover three things:
    1. Data loading — correct format, plausible values
    2. Feature engineering — physics correctness, no NaN
    3. Model — R² above threshold, cross-cycle generalisation
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.data_loader import load_cycle, load_all_cycles
from src.feature_engineering import add_features, cycle_summary
from src.model import train_model, evaluate, predict_single

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def raw_cycles():
    return load_all_cycles(DATA_DIR)

@pytest.fixture(scope="module")
def feat_cycles(raw_cycles):
    return {name: add_features(df) for name, df in raw_cycles.items()}

@pytest.fixture(scope="module")
def trained_model(feat_cycles):
    train_df = pd.concat(
        [feat_cycles["udds"], feat_cycles["us06"]], ignore_index=True
    )
    model, scaler, cv_scores = train_model(train_df)
    return model, scaler, cv_scores


# ── Data loading ──────────────────────────────────────────────────────────────

def test_all_cycles_loaded(raw_cycles):
    assert set(raw_cycles.keys()) == {"udds", "hwfet", "us06"}

def test_required_columns(raw_cycles):
    for name, df in raw_cycles.items():
        assert "time_s"    in df.columns, f"{name}: missing time_s"
        assert "speed_mph" in df.columns, f"{name}: missing speed_mph"
        assert "speed_kmh" in df.columns, f"{name}: missing speed_kmh"

def test_speed_values_plausible(raw_cycles):
    """All speeds should be between 0 and 200 km/h."""
    for name, df in raw_cycles.items():
        assert df["speed_kmh"].min() >= 0,   f"{name}: negative speed"
        assert df["speed_kmh"].max() <= 200,  f"{name}: unrealistic speed"

def test_udds_duration(raw_cycles):
    """UDDS should be approximately 1372 seconds."""
    assert raw_cycles["udds"]["time_s"].max() >= 1370

def test_hwfet_duration(raw_cycles):
    """HWFET should be approximately 765 seconds."""
    assert raw_cycles["hwfet"]["time_s"].max() >= 760


# ── Feature engineering ───────────────────────────────────────────────────────

def test_no_nan_after_features(feat_cycles):
    for name, df in feat_cycles.items():
        n_nan = df.isna().sum().sum()
        assert n_nan == 0, f"{name}: {n_nan} NaN values after feature engineering"

def test_energy_positive(feat_cycles):
    """Energy drawn from battery must always be positive."""
    for name, df in feat_cycles.items():
        assert (df["energy_j"] >= 0).all(), f"{name}: negative energy values"

def test_wh_per_km_positive(feat_cycles):
    for name, df in feat_cycles.items():
        assert (df["wh_per_km"] > 0).all(), f"{name}: non-positive Wh/km"

def test_distance_formula(feat_cycles):
    """distance_m should equal speed_ms × DT (= 1s)."""
    for name, df in feat_cycles.items():
        expected = df["speed_ms"] * 1.0
        pd.testing.assert_series_equal(
            df["distance_m"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
            rtol=1e-5,
        )

def test_highway_more_efficient_than_aggressive(feat_cycles):
    """
    HWFET (steady highway) should have lower mean Wh/km than US06 (aggressive).
    Aggressive driving = more acceleration = more inertia losses.
    """
    hwfet_eff = cycle_summary(feat_cycles["hwfet"])["wh_per_km"]
    us06_eff  = cycle_summary(feat_cycles["us06"])["wh_per_km"]
    assert hwfet_eff < us06_eff, (
        f"Expected HWFET ({hwfet_eff}) < US06 ({us06_eff})"
    )


# ── Model ─────────────────────────────────────────────────────────────────────

def test_cv_r2_above_threshold(trained_model):
    """CV R² on training set should be above 0.80."""
    _, _, cv_scores = trained_model
    assert cv_scores.mean() > 0.80, (
        f"CV R² too low: {cv_scores.mean():.3f}"
    )

def test_cross_cycle_r2(trained_model, feat_cycles):
    """Model trained on UDDS+US06 should generalise to HWFET with R² > 0.70."""
    model, scaler, _ = trained_model
    metrics = evaluate(model, scaler, feat_cycles["hwfet"])
    assert metrics["r2"] > 0.70, (
        f"Cross-cycle R² too low: {metrics['r2']}. "
        "Model is not generalising across duty cycles."
    )

def test_single_prediction_positive(trained_model):
    """predict_single should return a positive float."""
    model, scaler, _ = trained_model
    result = predict_single(model, scaler, speed_kmh=80, acceleration_ms2=0.0)
    assert isinstance(result, float)
    assert result > 0

def test_higher_speed_higher_consumption(trained_model):
    """At constant speed, higher speed should predict higher Wh/km (drag grows with v²)."""
    model, scaler, _ = trained_model
    low  = predict_single(model, scaler, speed_kmh=50,  acceleration_ms2=0.0)
    high = predict_single(model, scaler, speed_kmh=120, acceleration_ms2=0.0)
    assert high > low, f"Expected 120 km/h ({high}) > 50 km/h ({low})"
