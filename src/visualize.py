from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.detectors import DetectionResult
from src.evaluate import ANOMALY_TYPES

ANOMALY_COLORS = {
    "punktowa": "#e63946",
    "kontekstowa": "#f4a261",
    "zbiorowa": "#2a9d8f",
    "dryf": "#7209b7",
}


def generate_all_plots(
    df_full: pd.DataFrame,
    df_test: pd.DataFrame,
    results: list[DetectionResult],
    summary_df: pd.DataFrame,
    per_type_df: pd.DataFrame,
    output_dir: str = "results",
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True, "grid.alpha": 0.3})

    _plot_dataset_anomalies(df_full, os.path.join(output_dir, "01_dane_i_anomalie.png"))
    _plot_metrics_comparison(summary_df, os.path.join(output_dir, "02_porownanie_metod.png"))
    _plot_per_type_recall(per_type_df, os.path.join(output_dir, "03_wykrywalnosc_wg_typu.png"))
    _plot_test_detections(df_test, results, os.path.join(output_dir, "04_detekcja_na_szeregu.png"))


def _plot_dataset_anomalies(df_full: pd.DataFrame, path: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(df_full["timestamp"], df_full["temperature"], color="#457b9d", lw=0.9, label="Temperatura (odczyt)")

    for atype, color in ANOMALY_COLORS.items():
        sub = df_full[df_full["anomaly_type"] == atype]
        if not sub.empty:
            ax.scatter(sub["timestamp"], sub["temperature"], color=color, s=26, zorder=4, label=f"Anomalia: {atype}")

    split_ts = df_full["timestamp"].iloc[int(0.6 * len(df_full))]
    ax.axvline(split_ts, color="#1d3557", linestyle="--", lw=1.3, label="Podział train / test (60/40)")

    ax.set_title("Symulowany szereg czasowy temperatury IoT ze wstrzykniętymi anomaliami")
    ax.set_xlabel("Czas")
    ax.set_ylabel("Temperatura [°C]")
    ax.legend(loc="upper right", ncol=3, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_metrics_comparison(summary_df: pd.DataFrame, path: str) -> None:
    methods = summary_df["Metoda"]
    x = np.arange(len(methods))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    ax1.bar(x - width, summary_df["Precision"], width, label="Precision", color="#457b9d")
    ax1.bar(x, summary_df["Recall"], width, label="Recall (czułość)", color="#2a9d8f")
    ax1.bar(x + width, summary_df["F1-score"], width, label="F1-score", color="#e76f51")
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=12)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Wartość metryki [0-1]")
    ax1.set_title("Skuteczność detekcji (Precision, Recall, F1)")
    ax1.legend()

    bars = ax2.bar(methods, summary_df["Fałszywe alarmy (FP)"], color=["#8d99ae", "#457b9d", "#2a9d8f", "#7209b7"])
    ax2.set_title("Liczba fałszywych alarmów (False Positives)")
    ax2.set_ylabel("Liczba fałszywych alarmów [szt.]")
    ax2.tick_params(axis="x", rotation=12)
    for bar in bars:
        h = bar.get_height()
        ax2.annotate(f"{int(h)}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3),
                     textcoords="offset points", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_per_type_recall(per_type_df: pd.DataFrame, path: str) -> None:
    methods = per_type_df["Metoda"]
    x = np.arange(len(ANOMALY_TYPES))
    width = 0.19

    fig, ax = plt.subplots(figsize=(11, 4.8))
    colors = ["#8d99ae", "#457b9d", "#2a9d8f", "#7209b7"]

    for i, (_, row) in enumerate(per_type_df.iterrows()):
        vals = [row[t] * 100.0 for t in ANOMALY_TYPES]
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, vals, width, label=row["Metoda"], color=colors[i])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}%", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([t.capitalize() for t in ANOMALY_TYPES])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Wykrywalność (Recall) [%]")
    ax.set_title("Skuteczność wykrywania w podziale na typ anomalii")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_test_detections(df_test: pd.DataFrame, results: list[DetectionResult], path: str) -> None:
    fig, axes = plt.subplots(len(results), 1, figsize=(13, 9.5), sharex=True)
    y_true = df_test["is_anomaly"].to_numpy()
    ts = df_test["timestamp"]
    temp = df_test["temperature"]

    for ax, res in zip(axes, results):
        ax.plot(ts, temp, color="#457b9d", lw=0.8, label="Temperatura")
        tp_mask = (y_true == 1) & (res.y_pred == 1)
        fp_mask = (y_true == 0) & (res.y_pred == 1)
        fn_mask = (y_true == 1) & (res.y_pred == 0)

        ax.scatter(ts[tp_mask], temp[tp_mask], color="#2a9d8f", s=24, zorder=4, label="Wykryta anomalia (TP)")
        ax.scatter(ts[fp_mask], temp[fp_mask], color="#e63946", marker="x", s=34, zorder=5, label="Fałszywy alarm (FP)")
        ax.scatter(ts[fn_mask], temp[fn_mask], color="#f4a261", marker="^", s=28, zorder=4, label="Przeoczona (FN)")

        ax.set_ylabel("Temp [°C]")
        ax.set_title(res.name, loc="left", fontsize=10, fontweight="bold")
        ax.legend(loc="upper right", ncol=4, fontsize=8)

    axes[-1].set_xlabel("Czas (zbiór testowy)")
    fig.suptitle("Porównanie alarmów na zbiorze testowym", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
