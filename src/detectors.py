from __future__ import annotations

import time
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "temperature",
    "humidity",
    "dev_from_mean",
    "dev_from_long_mean",
    "rolling_std",
    "diff_prev",
    "rolling_zero_diff",
    "hour_sin",
    "hour_cos",
]

#Wynik działania detektora na zbiroze testowym
@dataclass
class DetectionResult:
    name: str
    y_pred: np.ndarray
    y_prob: np.ndarray
    train_time_s: float
    predict_time_s: float


def build_features(df: pd.DataFrame, window: int = 24) -> pd.DataFrame:
    #Wyznaczanie cech na podstawie szeregu czasowego
    feat = pd.DataFrame(index=df.index)
    temp = df["temperature"]

    rolling_mean = temp.shift(1).rolling(window=window, min_periods=4).mean().bfill()
    rolling_long_mean = temp.shift(1).rolling(window=96, min_periods=12).mean().bfill()
    rolling_std = temp.shift(1).rolling(window=window, min_periods=4).std().bfill().replace(0.0, 1e-6)

    diff_prev = temp.diff().fillna(0.0)
    # Liczba kolejnych kroków bez zmiany wartości
    rolling_zero_diff = (diff_prev.abs() < 1e-4).astype(float).rolling(window=4, min_periods=1).sum()

    feat["temperature"] = temp
    feat["humidity"] = df["humidity"]
    feat["dev_from_mean"] = temp - rolling_mean
    feat["dev_from_long_mean"] = temp - rolling_long_mean
    feat["rolling_std"] = rolling_std
    feat["diff_prev"] = diff_prev
    feat["rolling_zero_diff"] = rolling_zero_diff
    feat["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)

    return feat


def detect_zscore(
    df_test: pd.DataFrame,
    window: int = 24,
    threshold: float = 3.0,
) -> DetectionResult:
    #Z-score metoda bez uczenia
    t0 = time.perf_counter()
    temp = df_test["temperature"]
    rolling_mean = temp.shift(1).rolling(window=window, min_periods=4).mean().bfill()
    rolling_std = temp.shift(1).rolling(window=window, min_periods=4).std().bfill().replace(0.0, 1e-6)

    z_scores = ((temp - rolling_mean) / rolling_std).abs().fillna(0.0).to_numpy()
    y_pred = (z_scores > threshold).astype(int)
    y_prob = np.clip(z_scores / (threshold * 2.0), 0.0, 1.0)
    t1 = time.perf_counter()

    return DetectionResult(
        name="Z-score",
        y_pred=y_pred,
        y_prob=y_prob,
        train_time_s=0.0,
        predict_time_s=t1 - t0,
    )


def _run_sklearn_detector(
    name: str,
    model,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
) -> DetectionResult:
    #Wspólny trening modeli
    t_train_start = time.perf_counter()
    model.fit(X_train, y_train)
    t_train_end = time.perf_counter()

    t_pred_start = time.perf_counter()
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    t_pred_end = time.perf_counter()

    return DetectionResult(
        name=name,
        y_pred=y_pred,
        y_prob=y_prob,
        train_time_s=t_train_end - t_train_start,
        predict_time_s=t_pred_end - t_pred_start,
    )


def run_all_detectors(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    window: int = 24,
    z_threshold: float = 3.0,
    seed: int = 42,
) -> list[DetectionResult]:
    #Uruchamianie 4 metod detekcji
    X_train = build_features(df_train, window=window)[FEATURE_COLUMNS]
    y_train = df_train["is_anomaly"].to_numpy()
    X_test = build_features(df_test, window=window)[FEATURE_COLUMNS]

    results: list[DetectionResult] = []

    # 1. Z-score
    results.append(detect_zscore(df_test, window=window, threshold=z_threshold))

    # 2. Naiwny Bayes
    nb_model = GaussianNB()
    results.append(_run_sklearn_detector("Naiwny Bayes", nb_model, X_train, y_train, X_test))

    # 3. Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=120,
        max_depth=10,
        class_weight="balanced",
        random_state=seed,
    )
    results.append(_run_sklearn_detector("Random Forest", rf_model, X_train, y_train, X_test))

    # 4. Sieć neuronowas
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    oversampled_pos = rng.choice(pos_idx, size=len(neg_idx) // 2, replace=True)
    bal_idx = np.concatenate([neg_idx, oversampled_pos])
    rng.shuffle(bal_idx)

    mlp_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=800,
                    alpha=1e-3,
                    random_state=seed,
                ),
            ),
        ]
    )
    results.append(
        _run_sklearn_detector(
            "Sieć neuronowa",
            mlp_model,
            X_train.iloc[bal_idx],
            y_train[bal_idx],
            X_test,
        )
    )

    return results
