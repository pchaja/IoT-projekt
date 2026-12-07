"""Ewaluacja metod detekcji anomalii pod kątem skuteczności i fałszywych alarmów."""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from src.detectors import DetectionResult

ANOMALY_TYPES = ["punktowa", "kontekstowa", "zbiorowa", "dryf"]


def evaluate_results(
    df_test: pd.DataFrame,
    results: list[DetectionResult],
    output_dir: str = "results",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    #Liczenie metryk
    os.makedirs(output_dir, exist_ok=True)
    y_true = df_test["is_anomaly"].to_numpy()
    types = df_test["anomaly_type"].to_numpy()

    summary_rows = []
    per_type_rows = []

    for res in results:
        tn, fp, fn, tp = confusion_matrix(y_true, res.y_pred, labels=[0, 1]).ravel()
        fpr = (fp / (fp + tn)) * 100.0 if (fp + tn) > 0 else 0.0

        summary_rows.append(
            {
                "Metoda": res.name,
                "Accuracy": round(accuracy_score(y_true, res.y_pred), 4),
                "Precision": round(precision_score(y_true, res.y_pred, zero_division=0), 4),
                "Recall": round(recall_score(y_true, res.y_pred, zero_division=0), 4),
                "F1-score": round(f1_score(y_true, res.y_pred, zero_division=0), 4),
                "TP": int(tp),
                "Fałszywe alarmy (FP)": int(fp),
                "Przeoczone (FN)": int(fn),
                "FPR [%]": round(fpr, 2),
                "Czas treningu [ms]": round(res.train_time_s * 1000.0, 2),
                "Czas predykcji [ms]": round(res.predict_time_s * 1000.0, 2),
            }
        )

        row_type = {"Metoda": res.name}
        for atype in ANOMALY_TYPES:
            mask = types == atype
            if np.any(mask):
                detected = int(np.sum(res.y_pred[mask] == 1))
                total = int(np.sum(mask))
                row_type[atype] = round(detected / total, 4)
            else:
                row_type[atype] = 0.0
        per_type_rows.append(row_type)

    summary_df = pd.DataFrame(summary_rows)
    per_type_df = pd.DataFrame(per_type_rows)

    summary_df.to_csv(os.path.join(output_dir, "metrics_summary.csv"), index=False)
    per_type_df.to_csv(os.path.join(output_dir, "per_type_recall.csv"), index=False)

    return summary_df, per_type_df
