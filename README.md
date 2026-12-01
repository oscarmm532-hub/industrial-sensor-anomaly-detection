# Industrial Sensor Anomaly Detection (Predictive Maintenance)

An unsupervised Machine Learning pipeline built with **Python**, **Scikit-Learn (`IsolationForest`)**, and **Matplotlib** to detect early mechanical degradation and critical anomalies across multi-sensor industrial turbine telemetry.

## Pipeline Architecture
```mermaid
flowchart LR
    A[Multi-Sensor Telemetry<br/>RPM • Temp • Vibration • Pressure] --> B[StandardScaler<br/>Feature Normalization]
    B --> C[Isolation Forest<br/>Unsupervised Outlier Detection]
    C --> D[Diagnostic Report<br/>anomaly_detection_report.png]
```

## Diagnostic Output: Detected Equipment Anomalies
<img width="850" alt="Industrial Turbine Telemetry Anomaly Detection" src="https://github.com/user-attachments/assets/da9b2ca8-ebf6-4fbd-b523-8291bc044862" />

## Project Structure
* `src/detect_anomalies.py` — Simulates multi-sensor industrial readings with injected fault events (bearing wear, hydraulic pressure drop, thermal overheating), trains an unsupervised `IsolationForest` model, evaluates Precision/Recall/F1, and renders the 3-panel diagnostic chart.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Unsupervised Fault Detection:** Identifies abnormal operating regimes without requiring labeled failure examples during training.
* **Multi-Sensor Correlation:** Evaluates joint deviations across rotational speed (RPM), temperature (°C), vibration (mm/s), and hydraulic pressure (PSI).
* **Quantitative Validation:** Benchmarks unsupervised predictions against ground-truth fault windows using **Precision**, **Recall**, and **F1-Score**.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/industrial-sensor-anomaly-detection.git](https://github.com/oscarmm532-hub/industrial-sensor-anomaly-detection.git)
cd industrial-sensor-anomaly-detection
pip install -r requirements.txt
python src/detect_anomalies.py
```





