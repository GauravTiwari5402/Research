# Machine Learning-Based Multi-Sensor Embedded Framework for Real-Time Confined Space Safety Monitoring

[![Conference](https://img.shields.io/badge/IEEE-ISDDC%202026%20Accepted-blue)]()
[![Python](https://img.shields.io/badge/Python-3.10%2B-green)]()
[![Hardware](https://img.shields.io/badge/Hardware-Arduino%20Nano%20%7C%20ESP8266-orange)]()

Repository containing the cleaned and enhanced multi-sensor dataset, preprocessing pipeline, leakage-safe session-based machine learning benchmarks, fault-aware inference engine, and embedded firmware for **Real-Time Confined Space Safety Monitoring** (M.Tech CSE Dissertation, Pranveer Singh Institute of Technology, Kanpur).

---

## 1. Repository Structure

```text
confined_space_safety_ml/
├── data/
│   ├── raw/
│   │   └── feeds_raw.csv                          # Original ThingSpeak multi-sensor telemetry export (2,970 rows)
│   └── processed/
│       └── confined_space_enhanced_dataset.csv    # Cleaned, session-segmented & 4-class labelled dataset (2,966 rows, 29 features)
├── firmware/
│   └── confined_space_node.ino                    # Arduino Nano + NodeMCU ESP8266 acquisition & local fail-safe alert firmware
├── models/
│   ├── random_forest_stage_1_base.joblib          # Stage 1 Random Forest baseline (6 raw channels, 80/20 split)
│   ├── random_forest_stage_2_extended.joblib      # Stage 2 Random Forest (16 fused features, session-based split)
│   ├── decision_tree.joblib                       # Lightweight Decision Tree (8.12 KB, 0.15 ms latency)
│   ├── support_vector_machine_rbf.joblib          # RBF-SVM classifier
│   ├── k-nearest_neighbors_k5.joblib              # Distance-weighted k-NN (k=5)
│   ├── logistic_regression.joblib                 # Balanced Logistic Regression
│   └── gaussian_naive_bayes.joblib                # Gaussian Naive Bayes
├── results/
│   ├── model_comparison_metrics.csv               # Full benchmark table across 7 ML models + threshold baseline
│   └── figures/
│       ├── class_distribution.png                 # 4-class dataset distribution
│       ├── confusion_matrix_rf_stage2.png         # Stage 2 Random Forest confusion matrix
│       └── model_comparison.png                   # Session-based comparative accuracy, F1, and Hazardous recall
├── src/
│   ├── preprocess.py                              # Raw ThingSpeak cleaning, fault flagging, session extraction & labelling
│   ├── train_evaluate.py                          # Stage 1 & Stage 2 training, Min-Max scaling & leakage-safe evaluation
│   └── inference_alert.py                         # Fault-aware inference engine (Layer 3 & Layer 4 safety response)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 2. Dataset Enhancement Summary (`data/processed/confined_space_enhanced_dataset.csv`)

The raw ThingSpeak export (`feeds (1).csv`, 2,970 records collected between June 2025 and December 2026) was enhanced to resolve hardware artifacts and align with the 5-layer architecture:

1. **Schema Standardization & Artifact Removal:** Dropped empty ThingSpeak metadata columns (`latitude`, `longitude`, `elevation`, `status`), removed 4 initial boot/test rows (`entry_id` 1–4), and mapped `field1`–`field8` to physical sensor channels (`temperature_c`, `humidity_pct`, `mq135_aqi_raw`, `mq4_ch4_raw`, `proximity_cm`, `mq2_combustible_raw`, `gps_latitude`, `gps_longitude`).
2. **Session Segmentation (`session_id`):** Grouped 2,966 valid observations into **33 experimental sessions** (splitting whenever consecutive timestamps differ by $>30$ minutes) to prevent temporal data leakage between train and test partitions.
3. **Sensor Fault Detection & Imputation:** Flagged 379 simultaneous `(0, 0)` DHT11 dropouts via `dht11_fault` and indoor/underground GPS signal losses via `gps_fix_valid` + `gps_lat_last_known`/`gps_lon_last_known`.
4. **Multi-Sensor Fusion Features:** Added 3-step rolling averages (`_roll3`), first-order temporal derivatives (`_delta`), composite gas sum (`total_gas_raw_sum`), and `temp_humidity_ratio`.
5. **Four-Class Reference Hazard Labelling:**
   - **Safe (`0`):** 1,479 samples (49.87%) — Clean ambient baseline
   - **Warning (`1`):** 937 samples (31.59%) — Moderate gas/thermal elevation requiring ventilation
   - **Hazardous (`2`):** 489 samples (16.49%) — Elevated combustible/methane/AQI exposure requiring evacuation
   - **Critical (`3`):** 61 samples (2.06%) — Severe multi-gas surge requiring immediate emergency response

---

## 3. Benchmark Results (`results/model_comparison_metrics.csv`)

| Model | Evaluation Protocol | Accuracy (%) | Weighted F1 (%) | Hazardous Recall (%) | Critical Recall (%) | Latency (ms) | Size (KB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Stage 1 Base)** | 80/20 Stratified | 99.83 | 99.83 | 100.00 | 91.67 | 7.70 | 1742.55 |
| **Decision Tree** | Session-Based Group Split | 95.24 | 95.31 | 85.48 | 70.59 | 0.15 | 8.12 |
| **Random Forest (Stage 2 Extended)** | Session-Based Group Split | 91.03 | 91.07 | 80.65 | 94.12 | 7.49 | 1405.52 |
| **Support Vector Machine (RBF)** | Session-Based Group Split | 84.98 | 84.73 | 93.55 | 100.00 | 0.28 | 146.91 |
| **k-Nearest Neighbors (k=5)** | Session-Based Group Split | 81.32 | 79.74 | 37.10 | 88.24 | 4.69 | 323.65 |
| **Single-Sensor Threshold (MQ135)** | Session-Based Group Split | 75.82 | 72.47 | 61.29 | 88.24 | 0.001 | 0.50 |
| **Gaussian Naive Bayes** | Session-Based Group Split | 75.64 | 72.55 | 0.00 | 94.12 | 0.23 | 3.27 |
| **Logistic Regression** | Session-Based Group Split | 71.25 | 69.81 | 12.90 | 94.12 | 0.13 | 2.85 |

---

## 4. Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate enhanced dataset from raw ThingSpeak CSV
python src/preprocess.py --input data/raw/feeds_raw.csv --output data/processed/confined_space_enhanced_dataset.csv

# 3. Train and benchmark Stage 1 & Stage 2 classifiers
python src/train_evaluate.py

# 4. Run fault-aware inference engine
python src/inference_alert.py
```

---

## 5. Citation & Academic Context

- **Author:** Gaurav Tiwari (Roll No.: `2501640105006`), M.Tech (Computer Science & Engineering), Pranveer Singh Institute of Technology (PSIT), Kanpur.
- **Supervisors:** Dr. Kumar Saurabh (Associate Professor, CSE) & Prof. (Dr.) Raghuraj Singh Suryavanshi (Additional Director, PSIT Kanpur).
- **Conference Publication:** *Smart Multi-Sensor Embedded Framework for Real-Time Confined Space Safety Monitoring Using Machine Learning*, Accepted at **ISDDC-2026 (IEEE)**.
