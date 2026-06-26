"""
EdgePulse BatteryGuard AI - Train MVP Battery Anomaly Model

This script generates a synthetic EV battery-cell dataset and trains an IsolationForest
anomaly detector. It is made for hackathon MVP/demo use.

Run:
    python train_battery_anomaly_model.py
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix


BASE_DIR = Path(__file__).resolve().parent
RANDOM_SEED = 42

FEATURE_COLS = [
    "voltage",
    "current",
    "temperature",
    "soc",
    "charge_rate_c",
    "internal_resistance_proxy",
    "temp_rise_rate",
    "voltage_delta_from_pack_avg",
    "temp_delta_from_pack_avg",
    "cell_imbalance_score",
]


def generate_synthetic_data(output_path: Path) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    n_packs = 60
    cells_per_pack = 12
    steps_per_pack = 120

    rows = []
    for pack_id in range(1, n_packs + 1):
        base_current = rng.normal(28, 4)
        base_soc = rng.uniform(45, 95)
        ambient = rng.normal(31, 2)
        pack_age = rng.uniform(0.02, 0.25)

        anomaly_cell = rng.integers(1, cells_per_pack + 1)
        anomaly_start = rng.integers(75, 105)

        for t in range(steps_per_pack):
            current = base_current + 8 * np.sin(t / 18) + rng.normal(0, 1.2)
            soc = max(5, base_soc - t * rng.uniform(0.08, 0.18))
            charge_rate_c = abs(current) / 50

            for cell in range(1, cells_per_pack + 1):
                cell_health_bias = rng.normal(0, 0.006)
                voltage = 3.2 + (soc / 100) * 0.95 + rng.normal(0, 0.012) - pack_age * 0.04 + cell_health_bias
                temperature = ambient + 0.10 * abs(current) + 0.012 * t + rng.normal(0, 0.45) + pack_age * 3
                internal_resistance_proxy = (temperature / max(abs(current), 1)) * 0.015 + rng.normal(0, 0.001)
                temp_rise_rate = 0.012 + rng.normal(0, 0.006)

                label = 0
                anomaly_type = "normal"

                if t >= anomaly_start and cell == anomaly_cell and pack_id % 3 == 0:
                    label = 1
                    anomaly_type = "thermal_runaway_risk"
                    temperature += (t - anomaly_start) * 0.45 + rng.normal(3.5, 0.8)
                    voltage -= (t - anomaly_start) * 0.004 + rng.normal(0.04, 0.01)
                    internal_resistance_proxy += (t - anomaly_start) * 0.0009 + 0.025
                    temp_rise_rate += 0.16 + rng.normal(0, 0.02)

                if t >= anomaly_start and cell == anomaly_cell and pack_id % 5 == 0:
                    label = 1
                    anomaly_type = "voltage_imbalance"
                    voltage -= (t - anomaly_start) * 0.006 + rng.normal(0.07, 0.015)
                    internal_resistance_proxy += 0.018
                    temp_rise_rate += 0.04

                rows.append({
                    "pack_id": pack_id,
                    "timestamp": t,
                    "cell_id": cell,
                    "voltage": round(voltage, 4),
                    "current": round(current, 4),
                    "temperature": round(temperature, 4),
                    "soc": round(soc, 4),
                    "charge_rate_c": round(charge_rate_c, 4),
                    "internal_resistance_proxy": round(internal_resistance_proxy, 6),
                    "temp_rise_rate": round(temp_rise_rate, 4),
                    "label": label,
                    "anomaly_type": anomaly_type,
                })

    df = pd.DataFrame(rows)

    df["pack_voltage_avg"] = df.groupby(["pack_id", "timestamp"])["voltage"].transform("mean")
    df["pack_temp_avg"] = df.groupby(["pack_id", "timestamp"])["temperature"].transform("mean")
    df["voltage_delta_from_pack_avg"] = df["voltage"] - df["pack_voltage_avg"]
    df["temp_delta_from_pack_avg"] = df["temperature"] - df["pack_temp_avg"]
    df["cell_imbalance_score"] = abs(df["voltage_delta_from_pack_avg"]) * 100 + abs(df["temp_delta_from_pack_avg"]) * 0.8

    df = df[["pack_id", "timestamp", "cell_id"] + FEATURE_COLS + ["label", "anomaly_type"]]
    df.to_csv(output_path, index=False)
    return df


def train_model(df: pd.DataFrame) -> dict:
    train_df = df[df["label"] == 0].sample(n=min(3500, (df["label"] == 0).sum()), random_state=RANDOM_SEED)

    test_df = pd.concat([
        df[df["label"] == 0].sample(n=1000, random_state=7),
        df[df["label"] == 1].sample(n=min(1000, (df["label"] == 1).sum()), random_state=7),
    ]).sample(frac=1, random_state=RANDOM_SEED)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", IsolationForest(
            n_estimators=220,
            contamination=0.08,
            random_state=RANDOM_SEED,
            max_samples="auto",
        )),
    ])

    pipeline.fit(train_df[FEATURE_COLS])

    pred_raw = pipeline.predict(test_df[FEATURE_COLS])
    pred_label = np.where(pred_raw == -1, 1, 0)

    report = classification_report(test_df["label"], pred_label, output_dict=True, zero_division=0)
    cm = confusion_matrix(test_df["label"], pred_label).tolist()

    return {
        "pipeline": pipeline,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "report": report,
        "confusion_matrix": cm,
    }


def main():
    dataset_path = BASE_DIR / "synthetic_battery_cell_data.csv"
    model_path = BASE_DIR / "battery_anomaly_pipeline.pkl"
    report_path = BASE_DIR / "model_report.json"

    df = generate_synthetic_data(dataset_path)
    result = train_model(df)

    joblib.dump({
        "pipeline": result["pipeline"],
        "feature_cols": FEATURE_COLS,
        "model_type": "IsolationForest",
        "label_mapping": {"0": "normal", "1": "anomaly"},
        "notes": "MVP anomaly detector trained on normal synthetic EV battery-cell behavior.",
    }, model_path)

    report_data = {
        "model_name": "EdgePulse BatteryGuard AI - MVP Anomaly Model",
        "model_type": "IsolationForest",
        "features": FEATURE_COLS,
        "training_rows_normal_only": int(result["train_rows"]),
        "test_rows": int(result["test_rows"]),
        "confusion_matrix": result["confusion_matrix"],
        "classification_report": result["report"],
        "important_note": "Hackathon MVP model trained on synthetic data. Retrain with real battery datasets before real-world deployment.",
    }

    with open(report_path, "w") as f:
        json.dump(report_data, f, indent=2)

    print(f"Dataset saved: {dataset_path}")
    print(f"Model saved: {model_path}")
    print(f"Report saved: {report_path}")


if __name__ == "__main__":
    main()
