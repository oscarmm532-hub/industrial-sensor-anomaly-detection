# Industrial Sensor Anomaly Detection (Predictive Maintenance)

An unsupervised Machine Learning pipeline built with **Python**, **Scikit-Learn (`IsolationForest`)**, and **Matplotlib** to detect early mechanical degradation and critical anomalies across multi-sensor industrial turbine telemetry.

## Pipeline Architecture
```mermaid
flowchart LR
    A[Multi-Sensor Telemetry<br/>RPM • Temp • Vibration • Pressure] --> B[StandardScaler<br/>Feature Normalization]
    B --> C[Isolation Forest<br/>Unsupervised Outlier Detection]
    C --> D[Diagnostic Report<br/>anomaly_detection_report.png]


<img width="1950" height="1200" alt="image" src="https://github.com/user-attachments/assets/da9b2ca8-ebf6-4fbd-b523-8291bc044862" />




