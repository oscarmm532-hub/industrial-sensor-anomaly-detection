# Industrial Sensor Anomaly Detection (Predictive Maintenance)

An unsupervised Machine Learning pipeline built with **Python**, **Scikit-Learn (`IsolationForest`)**, and **Matplotlib** to detect early mechanical degradation and critical anomalies across multi-sensor industrial turbine telemetry.

## Pipeline Architecture
```mermaid
flowchart LR
    A[Multi-Sensor Telemetry<br/>RPM • Temp • Vibration • Pressure] --> B[StandardScaler<br/>Feature Normalization]
    B --> C[Isolation Forest<br/>Unsupervised Outlier Detection]
    C --> D[Diagnostic Report<br/>anomaly_detection_report.png]

![Uploading image.png…]()


