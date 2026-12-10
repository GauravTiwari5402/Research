# Confined-Space-Safety-ML

A reconstructed, reproducible Python workflow for the M.Tech dissertation:
**Machine Learning-Based Multi-Sensor Embedded Framework for Real-Time Confined Space Safety Monitoring.**

## Provenance — read first
The original Stage 1 ML source files are currently unavailable because they were lost. This repository is a **new reconstruction** of the documented Random Forest workflow. It is not claimed to be the original code that generated the conference-paper results.

The accepted-paper metrics (96.2% accuracy, 95.4% precision, 94.8% recall and 95.1% F1-score) are historical reported results. They have **not** been reproduced or independently verified by this repository. Any new metrics must be reported separately and tied to the exact dataset, labels, split method and run configuration.

## Documented Stage 1 configuration
- Features: MQ2, MQ4, air-quality index, temperature, humidity and proximity.
- Hardware described: Arduino Nano for acquisition; NodeMCU ESP8266 for wireless communication.
- Model: Random Forest; four classes: `Safe`, `Warning`, `Hazardous`, `Critical`.
- Report describes an 80:20 train-test split.
- The report does not clearly specify where the original classifier executed. Do not claim it ran on Arduino Nano or ESP8266 without evidence.

## Setup
Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset format
Put genuine recovered readings in `data/raw/sensor_readings.csv`.

Required columns:
`mq2,mq4,air_quality_index,temperature,humidity,proximity,label`

Optional column: `session_id` (recommended; identifies the experimental session).

- Labels must be documented labels, not model predictions.
- Do not derive labels from the same threshold rule you plan to compare against.
- Keep an untouched backup of raw readings.
- MQ readings are sensor responses, not certified ppm measurements without appropriate calibration.
- A blank header-only template is provided. It contains no fabricated readings.

## Validate and train
```bash
python src/validate_dataset.py --input data/raw/sensor_readings.csv
python src/train_model.py --input data/raw/sensor_readings.csv
```

The training script fits imputation and Min-Max scaling on the training partition only. If `session_id` exists, it uses a group-based holdout; otherwise it uses a stratified random split. A random split can overestimate generalisation when adjacent readings are correlated. Recover session identifiers where possible.

Outputs:
- `models/random_forest_pipeline.joblib`
- `reports/latest_run.json`

## Predict one observation
```bash
python src/predict.py --model models/random_forest_pipeline.joblib --mq2 120 --mq4 95 --air-quality-index 80 --temperature 29 --humidity 60 --proximity 35
```
Those numbers are interface placeholders only, not safety thresholds, calibrated concentrations or validated operating values.

## Software smoke test (not research evidence)
```bash
python src/demo_smoke_test.py
```
This uses artificial data solely to verify code execution. It is not sensor data, not the research dataset and its metrics must never be quoted as dissertation results.

## Suggested viva explanation
"The original Stage 1 source files are no longer available, so I reconstructed a reproducible Python workflow from the methodology documented in my progress report and accepted paper. I am keeping this implementation separate from the historical reported metrics. I will report new results only after validating recovered readings, documenting labels and running experiments."

## Limitations
- MQ sensors can exhibit cross-sensitivity, drift and environmental dependence.
- Stage 1 did not include a dedicated oxygen sensor; do not claim oxygen-deficiency detection.
- GPS may not work reliably underground or indoors.
- This research prototype does not replace certified gas detectors, prescribed atmospheric testing, ventilation, PPE or confined-space entry procedures.
- Do not conduct hazardous gas experiments without approved facilities, reference instruments and safety supervision.
