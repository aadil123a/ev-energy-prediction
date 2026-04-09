"""
src/model.py

Linear Regression model for EV energy efficiency prediction.

Why Linear Regression?
----------------------
The physics features we engineered have a direct linear relationship
with energy consumption at the row level:
    - drag_power, roll_power, inertia_power are already computed forces × velocity
    - the model learns weights that reflect how much each contributes
    - coefficients are directly interpretable in physical terms

This makes Linear Regression the right tool — not a limitation.
A more complex model (XGBoost, neural net) would give similar accuracy
but lose the interpretability that makes this project defensible in an interview.

Training strategy:
    Train on UDDS + US06  (city + aggressive)
    Test  on HWFET        (highway — unseen duty cycle)

This cross-cycle evaluation is more meaningful than a random train/test split.
It answers: "does the model generalise across different driving conditions?"
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


FEATURES = [
    "speed_kmh",        # vehicle speed
    "acceleration_ms2", # rate of speed change
    "drag_power_w",     # aerodynamic load
    "roll_power_w",     # rolling resistance load
    "inertia_power_w",  # acceleration energy cost
]
TARGET = "wh_per_km"


def train_model(train_df: pd.DataFrame):
    """
    Train a Linear Regression model on the provided data.

    StandardScaler is applied so coefficients are on the same scale
    and can be meaningfully compared in the feature importance plot.

    Returns
    -------
    model   : fitted LinearRegression
    scaler  : fitted StandardScaler (needed for predict_single)
    cv_scores : R² scores from 5-fold cross-validation on training data
    """
    X = train_df[FEATURES].values
    y = train_df[TARGET].values

    scaler  = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 5-fold cross-validation on training data
    cv_scores = cross_val_score(
        LinearRegression(), X_scaled, y, cv=5, scoring="r2"
    )

    model = LinearRegression()
    model.fit(X_scaled, y)

    return model, scaler, cv_scores


def evaluate(model: LinearRegression, scaler: StandardScaler,
             test_df: pd.DataFrame) -> dict:
    """
    Evaluate the model on a test DataFrame (e.g. HWFET cycle).

    Returns a dict of metrics:
        r2, mae, rmse, y_test, y_pred
    """
    X_test  = scaler.transform(test_df[FEATURES].values)
    y_test  = test_df[TARGET].values
    y_pred  = model.predict(X_test)

    return {
        "r2"    : round(r2_score(y_test, y_pred), 4),
        "mae"   : round(mean_absolute_error(y_test, y_pred), 2),
        "rmse"  : round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
        "y_test": y_test,
        "y_pred": y_pred,
    }


def feature_importance(model: LinearRegression) -> pd.Series:
    """
    Returns absolute coefficient values as feature importance.

    Because inputs are StandardScaled, coefficients are comparable:
    larger absolute value = stronger influence on predicted Wh/km.
    """
    return pd.Series(
        np.abs(model.coef_), index=FEATURES
    ).sort_values(ascending=True)   # ascending for horizontal barh plot


def predict_single(model, scaler, speed_kmh: float, acceleration_ms2: float,
                   drag_power_w: float = None, roll_power_w: float = None,
                   inertia_power_w: float = None) -> float:
    """
    Predict Wh/km for a single driving condition.

    If power values are not provided, they are computed from speed/acceleration
    using the same physics constants as feature_engineering.py.

    Example
    -------
    >>> predict_single(model, scaler, speed_kmh=80, acceleration_ms2=0.0)
    142.3
    """
    from src.feature_engineering import RHO, CD, A, CR, MASS, G, DRIVETRAIN_EFF

    speed_ms = speed_kmh / 3.6

    if drag_power_w is None:
        drag_power_w = 0.5 * RHO * CD * A * speed_ms ** 2 * speed_ms
    if roll_power_w is None:
        roll_power_w = CR * MASS * G * speed_ms
    if inertia_power_w is None:
        inertia_force = MASS * acceleration_ms2
        inertia_power_w = max(0.0, inertia_force * speed_ms)

    X = np.array([[speed_kmh, acceleration_ms2, drag_power_w,
                   roll_power_w, inertia_power_w]])
    X_scaled = scaler.transform(X)
    return round(float(model.predict(X_scaled)[0]), 1)
