"""
Fault-Aware Real-Time Hazard Inference & Alert Logic (Layer 3 & Layer 4)
Project: Machine Learning-Based Multi-Sensor Embedded Framework for Real-Time Confined Space Safety Monitoring
"""

import joblib
import numpy as np
import pandas as pd

INV_LABEL_MAP = {0: "Safe", 1: "Warning", 2: "Hazardous", 3: "Critical"}


class ConfinedSpaceSafetyEngine:
    def __init__(self, model_bundle_path: str = "models/random_forest_stage_2_extended.joblib"):
        bundle = joblib.load(model_bundle_path)
        self.model = bundle["model"]
        self.scaler = bundle["scaler"]
        self.features = bundle["features"]

    def validate_and_predict(self, sensor_payload: dict) -> dict:
        """
        Implements Section 3.4.4 Alert Logic:
        - Missing or invalid gas sensor readings trigger SENSOR_FAULT (never assumed Safe).
        - Combines ML classification with deterministic safety overrides.
        """
        required_gas_keys = ["mq2_combustible_raw", "mq4_ch4_raw", "mq135_aqi_raw"]
        for k in required_gas_keys:
            val = sensor_payload.get(k, None)
            if val is None or np.isnan(val) or val < 0:
                return {
                    "status": "SENSOR_FAULT",
                    "hazard_class": "Fault",
                    "local_alert": "LED_AMBER_BLINK + BUZZER_PULSE",
                    "reason": f"Invalid or missing primary sensor channel: {k}",
                }

        row_df = pd.DataFrame([sensor_payload])[self.features]
        X_scaled = self.scaler.transform(row_df.values)
        pred_idx = int(self.model.predict(X_scaled)[0])
        probs = self.model.predict_proba(X_scaled)[0]
        pred_class = INV_LABEL_MAP[pred_idx]

        alert_actions = {
            "Safe": "LED_GREEN_SOLID | BUZZER_OFF | CONTINUE_MONITORING",
            "Warning": "LED_YELLOW_SOLID | BUZZER_INTERMITTENT | VENTILATION_ADVISORY",
            "Hazardous": "LED_RED_BLINK | BUZZER_CONTINUOUS | EVACUATE_AND_LOG",
            "Critical": "LED_RED_STROBE | BUZZER_HIGH_PRIORITY | EMERGENCY_ALARM_AND_LOG",
        }

        return {
            "status": "VALID",
            "hazard_class": pred_class,
            "confidence": round(float(np.max(probs)), 4),
            "local_alert": alert_actions[pred_class],
            "dht11_fault": int(sensor_payload.get("dht11_fault", 0)),
        }


if __name__ == "__main__":
    engine = ConfinedSpaceSafetyEngine()
    sample_reading = {
        "mq2_combustible_raw": 16.0,
        "mq4_ch4_raw": 9.0,
        "mq135_aqi_raw": 145.0,
        "temperature_c": 31.0,
        "humidity_pct": 68.0,
        "proximity_cm": 12.0,
        "dht11_fault": 0,
        "gps_fix_valid": 0,
        "mq2_combustible_raw_roll3": 14.3,
        "mq4_ch4_raw_roll3": 7.5,
        "mq135_aqi_raw_roll3": 130.0,
        "mq2_combustible_raw_delta": 4.0,
        "mq4_ch4_raw_delta": 2.0,
        "mq135_aqi_raw_delta": 18.0,
        "total_gas_raw_sum": 170.0,
        "temp_humidity_ratio": 0.4493,
    }
    print("Inference Output:", engine.validate_and_predict(sample_reading))
