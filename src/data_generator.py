from __future__ import annotations

import os
import numpy as np
import pandas as pd


def _inject_anomalies_segment(
    temp: np.ndarray,
    hum: np.ndarray,
    labels: np.ndarray,
    types: np.ndarray,
    start_idx: int,
    end_idx: int,
    rng: np.random.Generator,
) -> None:
    #Wstrzykniecie anomalii
    span = end_idx - start_idx

    # 1. Anomalie punktowe (nagłe skoki)
    point_offsets = [int(0.08 * span), int(0.32 * span), int(0.62 * span), int(0.88 * span)]
    for off in point_offsets:
        idx = start_idx + off
        if idx < end_idx and labels[idx] == 0:
            spike = rng.choice([-1, 1]) * rng.uniform(22.0, 45.0)
            temp[idx] = np.clip(temp[idx] + spike, -15.0, 95.0)
            labels[idx] = 1
            types[idx] = "punktowa"

    # 2. Anomalie kontekstowe (wartość normalna dla dnia, ale w nocy gdy powinno być chłodno)
    night_candidates = []
    for i in range(start_idx + 10, end_idx - 10):
        step_in_day = i % 96
        if 2 <= step_in_day <= 16 and labels[i] == 0:
            night_candidates.append(i)

    if len(night_candidates) >= 24:
        c1 = night_candidates[len(night_candidates) // 4]
        c2 = night_candidates[(3 * len(night_candidates)) // 4]
        for c in (c1, c2):
            for k in range(c, min(c + 4, end_idx)):
                temp[k] = 25.5 + rng.normal(0.0, 0.3)
                hum[k] = 42.0 + rng.normal(0.0, 0.8)
                labels[k] = 1
                types[k] = "kontekstowa"

    # 3. Anomalie zbiorowe (zawieszony czujnik, ta sama wartość przez pewien czas)
    coll_starts = [start_idx + int(0.20 * span), start_idx + int(0.72 * span)]
    for cs in coll_starts:
        length = 7
        if cs + length < end_idx and np.all(labels[cs : cs + length] == 0):
            frozen_temp = float(temp[cs - 1])
            frozen_hum = float(hum[cs - 1])
            temp[cs : cs + length] = frozen_temp
            hum[cs : cs + length] = frozen_hum
            labels[cs : cs + length] = 1
            types[cs : cs + length] = "zbiorowa"

    # 4. Dryf (rozkalibrowany czujnik, systematyczny wzrost temperatury)
    drift_start = start_idx + int(0.42 * span)
    drift_len = min(48, int(0.10 * span))
    if drift_start + drift_len < end_idx:
        for step in range(drift_len):
            idx = drift_start + step
            if labels[idx] == 0:
                temp[idx] += (step + 1) * (8.5 / drift_len)
                if (step + 1) * (8.5 / drift_len) >= 1.5:
                    labels[idx] = 1
                    types[idx] = "dryf"


def generate_iot_dataset(
    n_points: int = 1920,
    seed: int = 42,
    output_path: str | None = "data/iot_sensor_data.csv",
) -> pd.DataFrame:
    #Generowanie symulowanych danych
    rng = np.random.default_rng(seed)

    timestamps = pd.date_range(start="2026-11-01 00:00:00", periods=n_points, freq="15min")
    hours = (timestamps.hour + timestamps.minute / 60.0).to_numpy()

    daily_cycle = 20.5 + 3.5 * np.sin(2 * np.pi * (hours - 9.0) / 24.0)
    temp = daily_cycle + rng.normal(0.0, 0.35, size=n_points)

    hum = 65.0 - 2.2 * (temp - 20.5) + rng.normal(0.0, 1.0, size=n_points)
    hum = np.clip(hum, 20.0, 95.0)

    labels = np.zeros(n_points, dtype=int)
    types = np.full(n_points, "normal", dtype=object)

    split_idx = int(0.6 * n_points)
    _inject_anomalies_segment(temp, hum, labels, types, 30, split_idx - 10, rng)
    _inject_anomalies_segment(temp, hum, labels, types, split_idx + 20, n_points - 10, rng)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature": np.round(temp, 3),
            "humidity": np.round(hum, 3),
            "hour": np.round(hours, 2),
            "is_anomaly": labels,
            "anomaly_type": types,
        }
    )

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)

    return df


if __name__ == "__main__":
    data = generate_iot_dataset()
    print("Wygenerowano zbiór danych:", data.shape)
    print(data["anomaly_type"].value_counts())
