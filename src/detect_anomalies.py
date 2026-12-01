import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler


def generate_telemetry_data(n_samples=1500):
  """Simula lecturas de sensores industriales cada 10 minutos con fallos inyectados."""
  np.random.seed(42)
  timestamps = pd.date_range(
      start="2026-10-01 00:00:00", periods=n_samples, freq="10min"
  )

  # Operación normal de turbina/compresor industrial
  rpm = np.random.normal(loc=3000, scale=45, size=n_samples)
  temperature = (
      68.0
      + 0.008 * (rpm - 3000)
      + np.random.normal(0, 1.5, n_samples)
  )
  vibration = (
      1.8
      + 0.0005 * (rpm - 3000)
      + np.random.normal(0, 0.18, n_samples)
  )
  pressure = (
      102.0
      + 0.012 * (rpm - 3000)
      + np.random.normal(0, 1.2, n_samples)
  )

  is_anomaly = np.zeros(n_samples, dtype=int)

  # Inyectar 3 eventos reales de degradación / fallo mecánico (aprox. 4% del total)
  # Evento 1: Desgaste de rodamientos (alta vibración y temperatura)
  idx_1 = slice(320, 342)
  vibration[idx_1] += np.linspace(1.4, 3.2, 22)
  temperature[idx_1] += np.linspace(6.0, 14.0, 22)
  is_anomaly[idx_1] = 1

  # Evento 2: Pérdida súbita de presión hidráulica y caída de RPM
  idx_2 = slice(810, 828)
  pressure[idx_2] -= np.random.uniform(14, 22, 18)
  rpm[idx_2] -= np.random.uniform(220, 350, 18)
  is_anomaly[idx_2] = 1

  # Evento 3: Sobrecalentamiento crítico en cámara térmica
  idx_3 = slice(1240, 1260)
  temperature[idx_3] += np.random.uniform(15, 24, 20)
  vibration[idx_3] += np.random.uniform(0.9, 1.6, 20)
  is_anomaly[idx_3] = 1

  df = pd.DataFrame({
      "timestamp": timestamps,
      "rpm": np.round(rpm, 1),
      "temperature_c": np.round(temperature, 2),
      "vibration_mms": np.round(vibration, 3),
      "pressure_psi": np.round(pressure, 2),
      "true_anomaly": is_anomaly,
  })
  return df


def run_anomaly_detection():
  df = generate_telemetry_data()
  feature_cols = ["rpm", "temperature_c", "vibration_mms", "pressure_psi"]

  # Estandarizar sensores antes de entrenar Isolation Forest
  scaler = StandardScaler()
  X_scaled = scaler.fit_transform(df[feature_cols])

  # Aprendizaje no supervisado: no usa la etiqueta true_anomaly para entrenar
  model = IsolationForest(
      n_estimators=200,
      contamination=0.04,
      random_state=42,
  )
  raw_preds = model.fit_predict(X_scaled)

  # IsolationForest devuelve -1 para anomalía y 1 para normal
  df["predicted_anomaly"] = np.where(raw_preds == -1, 1, 0)
  df["anomaly_score"] = -model.decision_function(X_scaled)

  precision, recall, f1, _ = precision_recall_fscore_support(
      df["true_anomaly"], df["predicted_anomaly"], average="binary"
  )
  print("=== Unsupervised Anomaly Detection Evaluation ===")
  print(f"Precision: {precision:.3f} | Recall: {recall:.3f} | F1-Score: {f1:.3f}")
  print("\nDetailed Classification Report:\n")
  print(classification_report(df["true_anomaly"], df["predicted_anomaly"]))

  # Generar panel visual de telemetría y alertas detectadas
  anomalies = df[df["predicted_anomaly"] == 1]

  fig, axes = plt.subplots(3, 1, figsize=(13, 8), dpi=150, sharex=True)

  # Panel 1: Temperatura
  axes[0].plot(
      df["timestamp"], df["temperature_c"], color="#334155", linewidth=1, label="Temperature (°C)"
  )
  axes[0].scatter(
      anomalies["timestamp"],
      anomalies["temperature_c"],
      color="#dc2626",
      s=22,
      zorder=5,
      label="Detected Anomaly",
  )
  axes[0].set_ylabel("Temp (°C)")
  axes[0].set_title(
      "Industrial Turbine Telemetry — Isolation Forest Anomaly Detection",
      fontsize=13,
      fontweight="bold",
      pad=10,
  )
  axes[0].grid(True, linestyle="--", alpha=0.4)
  axes[0].legend(loc="upper left")

  # Panel 2: Vibración
  axes[1].plot(
      df["timestamp"], df["vibration_mms"], color="#0284c7", linewidth=1, label="Vibration (mm/s)"
  )
  axes[1].scatter(
      anomalies["timestamp"],
      anomalies["vibration_mms"],
      color="#dc2626",
      s=22,
      zorder=5,
      label="Detected Anomaly",
  )
  axes[1].set_ylabel("Vibration (mm/s)")
  axes[1].grid(True, linestyle="--", alpha=0.4)
  axes[1].legend(loc="upper left")

  # Panel 3: Presión Hidráulica
  axes[2].plot(
      df["timestamp"], df["pressure_psi"], color="#059669", linewidth=1, label="Pressure (PSI)"
  )
  axes[2].scatter(
      anomalies["timestamp"],
      anomalies["pressure_psi"],
      color="#dc2626",
      s=22,
      zorder=5,
      label="Detected Anomaly",
  )
  axes[2].set_ylabel("Pressure (PSI)")
  axes[2].set_xlabel("Timestamp")
  axes[2].grid(True, linestyle="--", alpha=0.4)
  axes[2].legend(loc="upper left")

  plt.tight_layout()
  plt.savefig("anomaly_detection_report.png")
  print("\nDiagnostic plot saved successfully as: anomaly_detection_report.png")


if __name__ == "__main__":
  run_anomaly_detection()
