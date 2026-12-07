from __future__ import annotations

import pandas as pd

from src.data_generator import generate_iot_dataset
from src.detectors import run_all_detectors
from src.evaluate import evaluate_results
from src.visualize import generate_all_plots


def main() -> None:
    print("=== Analiza wykorzystania AI w detekcji anomalii w systemach IoT ===\n")

    # 1. Generowanie danych i wstrzyknięcie 4 typów anomalii
    df = generate_iot_dataset(n_points=1920, seed=42, output_path="data/iot_sensor_data.csv")
    split_idx = int(0.6 * len(df))
    df_train = df.iloc[:split_idx].copy()
    df_test = df.iloc[split_idx:].copy()

    print(f"Liczba wszystkich odczytów: {len(df)} (trening: {len(df_train)}, test: {len(df_test)})")
    print("Rozkład anomalii w całym zbiorze:")
    print(df["anomaly_type"].value_counts().to_string())
    print()

    # 2. Uruchomienie 4 metod detekcji
    results = run_all_detectors(df_train, df_test, window=24, z_threshold=3.0, seed=42)

    # 3. Ewaluacja wyników
    summary_df, per_type_df = evaluate_results(df_test, results, output_dir="results")

    # 4. Generowanie wykresów
    generate_all_plots(df, df_test, results, summary_df, per_type_df, output_dir="results")

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)

    print("=== Porównanie metod na zbiorze testowym ===")
    print(summary_df.to_string(index=False))
    print("\n=== Skuteczność (Recall) w podziale na typ anomalii ===")
    print(per_type_df.to_string(index=False))
    print("\nWyniki i wykresy zapisano w katalogach data/ oraz results/.")


if __name__ == "__main__":
    main()
